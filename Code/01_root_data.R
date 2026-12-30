###############################################################################
# Title: Create Train & Test Data
# Author: Jeongho Choi
# Latest: Jul 12, 2026
################################################################################

#########################################
# 1. Set-up
#########################################
# Clear the workspace to avoid accidental reuse of objects from a prior run.
# Load only the packages this script actually uses
rm(list=ls())

# Under a C locale (e.g. nohup/cron shells) R renders non-ASCII as literal
# "<U+XXXX>" when writing CSVs (found 2026-07-11 in quasi_sentences.csv).
# Force UTF-8 or refuse to run.
if (!grepl("UTF-8", Sys.getlocale("LC_CTYPE"))) {
  Sys.setlocale("LC_ALL", "en_US.UTF-8")
  if (!grepl("UTF-8", Sys.getlocale("LC_CTYPE")))
    stop("Non-UTF-8 locale (", Sys.getlocale("LC_CTYPE"),
         ") and en_US.UTF-8 unavailable; run with LC_ALL=en_US.UTF-8.")
}

library(pacman)

p_load(
  quanteda,
  tidyverse,
  lubridate,
  manifestoR,
  here,
  rio
)

# Language name to ISO code mapping (https://en.wikipedia.org/wiki/List_of_ISO_639_language_codes)
language_map <- c(
  english = "en", german = "de", french = "fr", dutch = "nl",
  spanish = "es", portuguese = "pt", italian = "it", swedish = "sv",
  finnish = "fi", greek = "el", danish = "da", hungarian = "hu",
  polish = "pl", slovak = "sk", slovenian = "sl", czech = "cs",
  estonian = "et", latvian = "lv", lithuanian = "lt", bulgarian = "bg",
  romanian = "ro", croatian = "hr", turkish = "tr", norwegian = "no",
  irish = "ga", maltese = "mt", luxembourgish = "lb", icelandic = "is",
  galician = "gl", catalan = "ca", japanese = "ja",  hebrew = "he",           
  albanian = "sq", armenian = "hy", bosnian = "bs",  `serbian-latin` = "sr", `serbian-cyrillic` = "sr",
  georgian = "ka", macedonian = "mk", russian = "ru", ukrainian = "uk", korean = "ko"            
)
normalize_language <- function(lang) {
  lang_clean <- tolower(trimws(as.character(lang)))
  ifelse(lang_clean %in% names(language_map), language_map[lang_clean], lang_clean)
}

# UTF-8 conversion with a loss report. Plain iconv() turns a string with any
# unconvertible byte into NA — the WHOLE text vanishes silently (and text_bi,
# computed before conversion, would still say the doc has text). Instead:
# count would-be losses, warn, and strip only the bad bytes (sub = "").
iconv_utf8 <- function(x, label) {
  strict <- iconv(x, from = "", to = "UTF-8")
  n_fail <- sum(!is.na(x) & is.na(strict))
  if (n_fail > 0) {
    warning(sprintf(
      "%s: %d text(s) contain non-UTF-8 bytes; stripping the offending bytes.",
      label, n_fail))
    return(iconv(x, from = "", to = "UTF-8", sub = ""))
  }
  strict
}

# Numeric ID parsing that stops on garbage instead of silently producing NA
# (as.numeric("12345a") -> NA would drop the link without a trace).
parse_numeric_id <- function(x, label) {
  raw <- trimws(as.character(x))
  parsed <- suppressWarnings(as.numeric(raw))
  bad <- !is.na(raw) & nzchar(raw) & is.na(parsed)
  if (any(bad)) {
    stop(label, " contains non-numeric ID token(s): ",
         paste(unique(raw[bad]), collapse = ", "))
  }
  parsed
}

# Same, but for OPTIONAL numeric fields where empty/NA is legitimate and means
# "no constraint" (fix-file year ranges). Critical distinction: a TYPO like
# "201O" must stop the run — silently becoming NA would widen the fix from
# "2010 onward" to EVERY year.
parse_optional_numeric <- function(x, label) {
  raw <- trimws(as.character(x))
  empty <- is.na(raw) | raw == ""
  parsed <- suppressWarnings(as.numeric(raw))
  bad <- !empty & is.na(parsed)
  if (any(bad)) {
    stop(label, " contains non-numeric value(s): ",
         paste(unique(raw[bad]), collapse = ", "))
  }
  parsed[empty] <- NA_real_
  parsed
}

#########################################
# 2. Calling the manifesto data set with adding text
#########################################
# Build manifesto-level raw text, language normalization.
# Final output: in-memory manifesto_with_text (CSV saved later from match data only)
  force_refresh <- FALSE #If want to update, please set it as True (#Last update: Jul 11, 2026)
  
  #Party_manifesto
  manifesto_data<-import(here("Data", "Raw", "MPDataset_MPDS2025a.csv"))
  manifesto_data<-manifesto_data %>% mutate(id = paste0(party, "_", date))
  manifesto_data<-manifesto_data %>% rename(edate_raw = edate) %>%
    mutate(edate=lubridate::dmy(edate_raw),
           electionyear = lubridate::year(edate))

  # A silently unparsed date would give electionyear = NA, and the party-year
  # dedup below would then collapse ALL of a party's bad-date manifestos into
  # one NA-year group — stop instead.
  bad_dates <- manifesto_data %>% filter(!is.na(edate_raw), is.na(edate))
  if (nrow(bad_dates) > 0) {
    print(bad_dates %>% dplyr::select(party, date, edate_raw))
    stop("Some CMP election dates could not be parsed.")
  }
  bad_keys <- manifesto_data %>% filter(is.na(party) | is.na(date) | is.na(electionyear))
  if (nrow(bad_keys) > 0) {
    stop(nrow(bad_keys), " manifesto rows have missing party, date, or electionyear.")
  }

  # Some parties have multiple manifestos within one year (double-election
  # years: Spain 2019, Greece 2012/2015, Turkey 2015, ...; 54 docs). Keep the
  # LATEST per (party, electionyear) only — decision 2026-07-11: CHES labels
  # are year-granular and refer to the year's later election, so the earlier
  # versions can never add training data; keeping them as unlabeled
  # prediction targets adds no value, and labeling both would pseudo-
  # replicate near-duplicate texts in CV.
  manifesto_data <- manifesto_data %>%
    arrange(party, edate) %>%
    group_by(party, electionyear) %>%
    arrange(desc(edate), .by_group = TRUE) %>%
    slice(1) %>%
    ungroup()
    
  mp_setapikey(here("Data", "Raw", "manifesto_apikey.txt"))
  # Cache is keyed to the CMP dataset version so a future MPDataset upgrade
  # cannot silently reuse text fetched under the old version (external review
  # 2026-07-11). Must match the CSV read above.
  CMP_VERSION <- "MPDS2025a"
  # Pin the text corpus to the version matching MPDS2025a (corpus "2025-1":
  # the newest originals in the cache were added in 2025-1, none later). Without this, mp_corpus() returns
  # the LATEST corpus, so any cache refill would store newer texts under the
  # MPDS2025a label (pipeline review 2026-12-30).
  CMP_CORPUS_VERSION <- "2025-1"
  mp_use_corpus_version(CMP_CORPUS_VERSION)
  cache_dir <- here("Data", "Processed", "rm", "cached_manifesto", CMP_VERSION) # cached corpora by country
  dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE) # create cache dir once if missing
    
  countries <- unique(manifesto_data$countryname)
  countries <- countries[!is.na(countries)] #drop na if exists
  text_meta_list <- list()
    
  #To avoid calling manifesto from the server everytime it is called
    for (target_country in countries) {
      cache_file <- file.path(cache_dir, paste0("manifesto_", target_country, ".rds")) # cache path per country
      if (!force_refresh && file.exists(cache_file)) { # reuse cached corpus to avoid repeated API calls
        combined <- readRDS(cache_file) # load cached combined corpus
      } else {
        available_manifesto <- mp_availability(countryname == target_country) # list available manifestos
        if (sum(available_manifesto$manifestos, na.rm = TRUE) == 0) next #No manifesto available

        quanteda_corpus <- mp_corpus(available_manifesto) %>% # download corpus once per country
          as.data.frame(with.meta = TRUE) %>% # keep metadata for later joins
          quanteda::corpus(docid_field = "manifesto_id", unique_docnames = FALSE) # build quanteda corpus

        annotations_logical <- as.logical(docvars(quanteda_corpus)$annotations) # track annotated status

        # A doc with annotations = NA would match NEITHER corpus_subset below
        # and silently vanish. Treat NA as unannotated (keep the text, fixed
        # chunking downstream) and say so.
        if (anyNA(annotations_logical)) {
          warning(sprintf("%s: %d document(s) have missing annotation status; treating as unannotated.",
                          target_country, sum(is.na(annotations_logical))))
          annotations_logical[is.na(annotations_logical)] <- FALSE
          quanteda::docvars(quanteda_corpus, "annotations") <- annotations_logical
        }

        #Collect all annotated or unannotated text
        # (`%in% FALSE` is NA-safe: any(c(F, NA)) is NA and would crash the if)
        combined <- if (any(annotations_logical %in% FALSE)) { # if there are unannotated docs, split them
          annotated <- corpus_subset(quanteda_corpus, annotations == TRUE) # keep annotated docs
          unannotated <- corpus_subset(quanteda_corpus, annotations == FALSE) %>% # take unannotated docs
            corpus_segment(pattern = ".", valuetype = "fixed", pattern_position = "after", extract_pattern = FALSE) # segment to sentences
          c(annotated, unannotated) # merge both sets
        } else {
          corpus_subset(quanteda_corpus, annotations == TRUE) # keep annotated docs only
        }
        
        combined <- corpus_group(combined, groups = id, concatenator = " ") # group by manifesto id
        saveRDS(combined, cache_file) # cache for reuse in other dataset variants
      }
      
      text_meta <- docvars(combined) %>%
        mutate(text = as.character(combined)) %>%
        rename(manifesto_id = id)
      
      text_meta <- text_meta %>% dplyr::select(manifesto_id, language, text)
      
      text_meta_list[[length(text_meta_list) + 1]] <- text_meta
    }
    
  text_meta_all <- bind_rows(text_meta_list)

  # Guard: a duplicated manifesto_id in the text table would silently
  # replicate manifesto rows in the join below.
  dup_text_ids <- text_meta_all %>% count(manifesto_id) %>% filter(n > 1)
  if (nrow(dup_text_ids) > 0) {
    print(dup_text_ids)
    stop("text_meta_all has duplicated manifesto_id values — inspect the corpus caches.")
  }

  manifesto_with_text <- manifesto_data %>%
    left_join(text_meta_all, by = c("id" = "manifesto_id"),
              relationship = "many-to-one")

  manifesto_with_text <- manifesto_with_text %>%
    mutate(text_bi = if_else(!is.na(text) & nzchar(text), 1L, 0L))
  
  manifesto_with_text <- manifesto_with_text %>% mutate(language_norm = normalize_language(language))

  # Diagnostic: language labels that did not normalize to an ISO code.
  # Known + accepted (author decision 2026-07-11): bosnian-cyrillic (1 doc),
  # montenegrin (43 docs) — all unlabeled prediction targets; remapping is a
  # substantive grouping choice deferred until their coverage is needed.
  unmapped_languages <- manifesto_with_text %>%
    distinct(language, language_norm) %>%
    filter(!is.na(language), !language_norm %in% unname(language_map))
  if (nrow(unmapped_languages) > 0) {
    message("Language labels without an ISO mapping (kept as-is):")
    print(unmapped_languages)
  }

  #For compatibility with python
  if ("text" %in% names(manifesto_with_text)) {
    manifesto_with_text$text <- iconv_utf8(manifesto_with_text$text, "manifesto_with_text")
  }

  sum(manifesto_with_text$text_bi) # 3290
  sum(manifesto_with_text$text_bi)/nrow(manifesto_with_text) # ~0.63 (share of docs with text)
  
#########################################
# 4. Combine CHES and Manifesto
#########################################
  # Use the master party link to align CHES party IDs with manifesto IDs.
  # Resolve one-to-one matches automatically and handle ambiguous cases manually.
  # Create two variants: (1) closest-in-time CHES evaluations and (2) averaged CHES evaluations.
  
  # Load CHES expert survey (party-level ideological scores across multiple waves)
  # Built by Code/00_ches_stack.R: 1999-2024 trend file + ROW-LEVEL wave
  # supplement (every (party, wave) evaluation missing from the trend — the
  # dropped countries TR/NO/CH/IS, dropped parties, and the 2017 flash wave).
  # Re-run 00_ches_stack.R first if CHES files change.
  ches_combine <- readRDS(here("Data", "Processed", "ches_stack.rds"))

  # Load master party linking table (maps CHES ↔ CMP ↔ ParlGov ↔ Partyfacts IDs)
  # from the PROJECT copy. Source of truth: Common_data/code/party_link.R →
  # Common_data/output/master_party_link.rds; to refresh, copy that file into
  # Data/ (verified identical on 2026-07-12). Keeping the read inside
  # the project makes the pipeline portable.
  link <- readRDS(here("Data", "Raw", "master_party_link.rds"))

  # Country names must match between CHES and Manifesto (the concordance guard
  # and the unmatched-party report both compare them as strings). Enforced,
  # not just printed: a CHES country absent from CMP would silently lose all
  # of that country's evaluations.
  ches_country <- unique(ches_combine$country_std)
  mani_country <- unique(manifesto_with_text$countryname)
  country_missing <- setdiff(na.omit(ches_country), na.omit(mani_country))
  if (length(country_missing) > 0) {
    stop("CHES countries absent from Manifesto data: ",
         paste(country_missing, collapse = ", "))
  }
  
  # Keep only the ID columns needed for linking
  link <- link %>%
    dplyr::select(id_ches, id_manifesto, id_parlgov, partyfacts_id)

  # Reshape link table so each row has a single CHES id (pipe-separated → one per row)
  # Then collapse manifesto IDs back per CHES id (one CHES → potentially multiple CMP)
  # collapse_ids drops NA tokens BEFORE pasting, so neither "NA" nor mixed
  # strings like "12345|NA" can survive (a stray pipe would misroute a clean
  # one-to-one party into the mixed branch in 4a).
  collapse_ids <- function(x) {
    vals <- unique(na.omit(as.character(x)))
    vals <- vals[vals != "NA" & nzchar(vals)]
    if (length(vals) == 0) NA_character_ else paste(vals, collapse = "|")
  }

  link_ches <- link %>% filter(!is.na(id_ches)) %>%
    tidyr::separate_rows(id_ches, sep = "\\|") %>%
    mutate(id_ches = parse_numeric_id(id_ches, "id_ches")) %>%
    group_by(id_ches) %>%
    summarise(id_manifesto = collapse_ids(id_manifesto),
              id_parlgov = collapse_ids(id_parlgov),
              partyfacts_id = collapse_ids(partyfacts_id)) %>%
    ungroup() %>%
    distinct()

  # Join CHES evaluations with linking table to get manifesto IDs
  ches2 <- ches_combine %>%
    left_join(link_ches, by = c("party_id" = "id_ches")) %>%
    rename(id_ches = party_id) %>%
    dplyr::select(country_std, all_of(colnames(link_ches)), everything())

  # UNION of the two link sources (crosswalk and CHES cmp_id)
  # The 19 parties where both sources exist but disagree turned out to carry COMPLEMENTARY era codes of the same party
  # (e.g., 306: crosswalk 41223 = Linke, cmp_id 41221 = PDS; CHES's cmp_id is wave-specific and tracks code changes).
  # Keeping both recovers +24 (party, electionyear) evaluations; era separation happens automatically in
  # the exact (id_manifesto, electionyear) join, and same-year collisions are
  # arbitrated in the drop_rows block below (guarded by 4d).
  union_codes <- function(link_codes, cmp) {
    toks <- character(0)
    if (!is.na(link_codes)) toks <- strsplit(link_codes, "\\|")[[1]]
    if (!is.na(cmp)) toks <- c(toks, as.character(cmp))
    toks <- unique(toks[nzchar(toks) & toks != "NA"])
    if (length(toks) == 0) NA_character_ else paste(toks, collapse = "|")
  }
  ches2 <- ches2 %>%
    rowwise() %>%
    mutate(id_manifesto = union_codes(id_manifesto, cmp_id)) %>%
    ungroup()

  # --- CMP coverage supplement (manually verified, optional) -----------------
  # Mirrors the ESS-side workflow (Common_data/code/ESS + ches_umatched_fix_*).
  # APPROVAL WORKFLOW for cmp_match_suggestions.csv candidates: add one row per
  # verified link to Data/Raw/cmp_unmatched_fix_direct.xlsx (or .csv) and
  # re-run this script. Columns:
  #   ches_party_id     CHES party id (id_ches)
  #   connected_cmp_id  verified CMP party code
  #   year_from/year_to OPTIONAL election-year range. When given, the fix
  #                     OVERRIDES the crosswalk link within that range only —
  #                     this handles party code changes (e.g. NEOS 1306: the
  #                     crosswalk points to LIF 42421 whose manifestos end in
  #                     1995, while 2013+ manifestos live under 42430). When
  #                     omitted, the fix applies to every year of that party.
  #   (extra documentation columns — party name, note, review_decision — ignored)
  # review_decision vocabulary (policy 2026-07-11; see 03_suggest_cmp_matches.py
  # docstring): accept_direct (same party, same code) / accept_lineage
  # (predecessor-successor code, substantive author call — NEOS<-LIF pattern)
  # / reject. NEVER approve on name similarity alone: CHES dates evaluations
  # to the most recent national election, so parties founded between
  # elections carry pre-founding electionyears (Swiss BDP->2007, Italian
  # MDP/SI->2013) that are fundamentally unmatchable and must stay unmatched.
  # Rows with connected_cmp_id = NA stay unlinked on purpose.
  # Candidates for review are exported below to cmp_unmatched_ches_parties.csv;
  # ranked name-match suggestions come from Code/03_suggest_cmp_matches.py.
  cmp_fix_xlsx <- here("Data", "Raw", "cmp_unmatched_fix_direct.xlsx")
  cmp_fix_csv  <- here("Data", "Raw", "cmp_unmatched_fix_direct.csv")
  if (file.exists(cmp_fix_xlsx) && file.exists(cmp_fix_csv)) {
    stop("Both cmp_unmatched_fix_direct.xlsx and .csv exist — delete one; ",
         "a stale xlsx would silently shadow the maintained csv.")
  }
  cmp_fix_file <- if (file.exists(cmp_fix_xlsx)) cmp_fix_xlsx else cmp_fix_csv
  if (file.exists(cmp_fix_file)) {
    cmp_fix <- import(cmp_fix_file)
    if (!"year_from" %in% names(cmp_fix)) cmp_fix$year_from <- NA
    if (!"year_to"   %in% names(cmp_fix)) cmp_fix$year_to   <- NA
    cmp_fix <- cmp_fix %>%
      transmute(id_ches = parse_numeric_id(ches_party_id, "cmp_fix$ches_party_id"),
                fix_id_manifesto = parse_numeric_id(connected_cmp_id, "cmp_fix$connected_cmp_id"),
                year_from = parse_optional_numeric(year_from, "cmp_fix$year_from"),
                year_to   = parse_optional_numeric(year_to, "cmp_fix$year_to")) %>%
      filter(!is.na(id_ches), !is.na(fix_id_manifesto)) %>%
      distinct()
    bad_ranges <- cmp_fix %>%
      filter(!is.na(year_from), !is.na(year_to), year_from > year_to)
    if (nrow(bad_ranges) > 0) {
      print(bad_ranges)
      stop("Some CMP fix rows have year_from later than year_to.")
    }
    # Guard: two fixes for the same CHES party with overlapping (or missing)
    # year ranges would silently overwrite each other — later rows win.
    fix_overlap <- cmp_fix %>%
      mutate(from = coalesce(year_from, -Inf), to = coalesce(year_to, Inf)) %>%
      inner_join(., ., by = "id_ches", relationship = "many-to-many",
                 suffix = c("", "_b")) %>%
      filter(fix_id_manifesto != fix_id_manifesto_b, from <= to_b, from_b <= to)
    if (nrow(fix_overlap) > 0) {
      print(fix_overlap %>% dplyr::select(id_ches, fix_id_manifesto, year_from, year_to,
                                          fix_id_manifesto_b, year_from_b, year_to_b))
      stop("cmp_unmatched_fix_direct has overlapping year ranges for the same CHES party.")
    }
    n_applied <- 0
    for (i in seq_len(nrow(cmp_fix))) {
      fx <- cmp_fix[i, ]
      hit <- ches2$id_ches == fx$id_ches &
        (is.na(fx$year_from) | ches2$electionyear >= fx$year_from) &
        (is.na(fx$year_to)   | ches2$electionyear <= fx$year_to)
      hit[is.na(hit)] <- FALSE
      if (sum(hit) == 0) {
        warning(sprintf(
          "CMP fix row %d matched no CHES rows (id_ches=%s, years=%s-%s) — check for typos.",
          i, fx$id_ches, fx$year_from, fx$year_to))
      }
      ches2$id_manifesto[hit] <- as.character(fx$fix_id_manifesto)
      n_applied <- n_applied + sum(hit)
      message(sprintf("  CMP fix: id_ches=%s -> %s (years %s-%s): %d rows",
                      fx$id_ches, fx$fix_id_manifesto,
                      ifelse(is.na(fx$year_from), "*", fx$year_from),
                      ifelse(is.na(fx$year_to),   "*", fx$year_to), sum(hit)))
    }
    message(sprintf("CMP supplement: %d fix rows applied to %d CHES evaluation rows.",
                    nrow(cmp_fix), n_applied))
  }

  # CHES parties still without any CMP link: exported further below (together
  # with year-mismatch cases) as hand-review candidates for the supplement file.
  ches_unlinked <- ches2 %>%
    filter(is.na(id_manifesto)) %>%
    distinct(id_ches, country_std, party, electionyear) %>%
    group_by(id_ches, country_std, party) %>%
    summarise(electionyears = paste(sort(unique(electionyear)), collapse = "|"),
              .groups = "drop") %>%
    mutate(reason = "no_cmp_link")

  # --- 4a. Separate one-to-one vs ambiguous (many-to-many) matches ---
  # Expand pipe-separated manifesto IDs so each CHES-manifesto pair is one row
  ches2 <- ches2 %>% filter(!is.na(id_manifesto)) %>%
    tidyr::separate_rows(id_manifesto, sep = "\\|") %>%
    mutate(id_manifesto = parse_numeric_id(id_manifesto, "id_manifesto"))

  # Country-concordance guard (embedded 2026-07-11; the initial audit found 0
  # mismatches): every CHES<->CMP pair — whether it came from the crosswalk,
  # the cmp_id fallback, or the manual fix file — must agree on country.
  # Catches crosswalk corruption, bad self-reported cmp_ids, and fix-file
  # typos whenever any of those sources is updated. Codes absent from the CMP
  # dataset cannot be checked (they cannot match anything either).
  cmp_country_map <- manifesto_data %>% distinct(party, countryname)
  concord_violations <- ches2 %>%
    distinct(id_ches, id_manifesto, country_std) %>%
    left_join(cmp_country_map, by = c("id_manifesto" = "party")) %>%
    filter(!is.na(countryname), !is.na(country_std), country_std != countryname)
  if (nrow(concord_violations) > 0) {
    print(concord_violations)
    stop(nrow(concord_violations),
         " CHES<->CMP link(s) disagree on country — inspect the crosswalk, ",
         "cmp_id fallback, or cmp_unmatched_fix_direct.csv before trusting the outputs.")
  }

  # Three cases after expansion:
  #   (a) 1 CHES ↔ 1 CMP  → clean, no action needed
  #   (b) N CHES → 1 CMP   → ambiguous, must pick one CHES per manifesto
  #   (c) 1 CHES → N CMP   → party changed CMP codes over time, resolve by year range

  # Identify clean one-to-one pairs by counting each node's degree in the
  # CHES<->CMP link graph: an edge is clean iff its CHES id links to exactly
  # one CMP code AND that CMP code links to exactly one CHES id.
  # (Replaced 2026-07-11, external review: the previous double-collapse could
  # route one edge of a chained party — e.g. CHES A-{X,Y}, CHES B-{Y,Z} —
  # into the clean branch, bypassing the year-range resolution in 4c. On
  # current data this affected 528-33230 and 603-31230; final labels were
  # unchanged because 4c/drop_rows handled the mixed-side remnants, but the
  # classification itself was wrong.)
  pairs <- ches2 %>% distinct(id_ches, id_manifesto)

  clean_pairs <- pairs %>%
    add_count(id_ches, name = "n_cmp_per_ches") %>%
    add_count(id_manifesto, name = "n_ches_per_cmp") %>%
    filter(n_cmp_per_ches == 1, n_ches_per_cmp == 1) %>%
    dplyr::select(id_ches, id_manifesto)

  # Split into clean (one-to-one) and ambiguous (mixed) sets
  ches2_one   <- ches2 %>% inner_join(clean_pairs, by = c("id_ches", "id_manifesto"))
  ches2_mixed <- ches2 %>% anti_join(clean_pairs, by = c("id_ches", "id_manifesto"))
  
  # --- 4b. Handle multiple CHES waves per party-year in one-to-one set ---
  # A party can have multiple CHES evaluations in the same election year
  # (e.g., CHES 2014 and CHES 2019 both cover an election in 2017)
  ches2_one <- ches2_one %>% group_by(id_ches, electionyear) %>% mutate(check = n())

  ches2_one_multi <- ches2_one %>% filter(check>1)  # parties with >1 CHES eval per election year
  ches2_one       <- ches2_one %>% filter(check==1)  # clean: exactly 1 eval per election year

  # Two strategies for resolving multiple CHES evaluations per election year:
  #   Approach 1 (match_close): pick the CHES wave closest in time to the election
  #   Approach 2 (match_avg):   average the numeric CHES scores across waves

  # Approach 1: pick the CHES wave closest in time to the election
  # (|year - electionyear| smallest; tie -> earlier wave for determinism).
  # NB: previously this sorted by wave year alone, i.e. "earliest wave" —
  # equivalent for all current cases but not the intended semantics.
  ches2_one_multi1 <- ches2_one_multi %>%
    group_by(id_ches, electionyear) %>%
    arrange(abs(year - electionyear), year, .by_group = TRUE) %>%
    slice(1) %>%
    ungroup()

  # Approach 2: average numeric CHES variables, keep non-numeric only if unanimous.
  # NB: non-target columns (incl. `year` and `party`) go through the unanimity
  # rule, so multi-wave averaged rows carry year/party = NA when waves disagree
  # — semantically correct ("wave year" is undefined for an average) and unused
  # by the Python consumers.
  stopifnot("eu_position" %in% names(ches2_one_multi),
            "eu_russia"   %in% names(ches2_one_multi))
  eu_vars <- names(ches2_one_multi)[
    which(names(ches2_one_multi) == "eu_position"):
      which(names(ches2_one_multi) == "eu_russia")
  ]
  eu_vars2 <- setdiff(names(ches2_one_multi), c("id_ches", "electionyear", eu_vars))

  # mean(all-NA, na.rm=TRUE) returns NaN, not NA — write NA_real_ instead so
  # the CSVs carry one consistent missing marker for Python.
  safe_mean <- function(x) {
    if (all(is.na(x))) NA_real_ else mean(x, na.rm = TRUE)
  }

  ches2_one_multi2 <- ches2_one_multi %>%
    group_by(id_ches, electionyear) %>%
    summarise(
      across(
        .cols = all_of(eu_vars),
        .fns = safe_mean
      ),
      across(
        .cols = all_of(eu_vars2),
        .fns  = ~ {
          vals <- unique(na.omit(.x))
          if (length(vals) == 1) vals else NA
        }
      ),
      .groups = "drop"
    )

  # Combine clean one-to-one with resolved multi-wave cases
  ches2_one1 <- bind_rows(ches2_one, ches2_one_multi1)  # for match_close
  ches2_one2 <- bind_rows(ches2_one, ches2_one_multi2)  # for match_avg
  
  # --- 4c. Resolve ambiguous (many-to-many) CHES ↔ CMP matches ---
  # These arise when parties changed CMP codes over time or multiple CHES parties
  # map to the same CMP code. Resolved manually using the CMP dashboard:
  # https://visuals.manifesto-project.wzb.eu/mpdb-shiny/cmp_dashboard_dataset/#
  message("Mixed-branch parties: ",
          paste(sort(unique(ches2_mixed$id_ches)), collapse = " "))

  #First one ches with multiple cmp
  #Greece Syriza (403): 34211 (1986 - 2000)/ 34020 (2004 - 2009)/ 34212 (2012-06 - 2019)
  #Italy (842): drop 32640, 32903, 32952 (can't identify which is which)
  #Italy (849): drop 32055, 32090 (can't identify which is which)
  #Bulgaria (2003): 80229 (1997)/ 80228 (1991-1994)/ 80221 (2001-2017)
  #Bulgaria (2104): 82529 (1990)/ 82523 (1992-2018)
  #Lithuania (2506): 88620 (1996-2004)/ 88621 (2008-2020)
  #Lithuania (2515): 88041 (2004)/ 88460 (2008-2016)
  #Slovenia (2902): 97320 (1990-2000)/ 97330 (2004-2018)
  #Slovenia (2903): 97321 (1996-2000)/ 97322 (2004-2018)
  #Croatia (3104): 81410 (1992-1999)/ 81042 (2003)
  #Luxembourg (3802): 23112 (1984, 1989)/ 23113 (1994 - 2013)
  
  ches2_mixed2 <- ches2_mixed %>% mutate(id_manifesto = case_when(
    #France (603 = PRG): the crosswalk wrongly links 31421 to 603.
    # Verified 2026-07-11: 31421 = Parti Radical (valoisien) = CHES 622 (PRV,
    # whose own cmp_id says 31421); 603 = PRG = 31230 (603 own cmp_id, all
    # waves). Without this rule 603 double-labels both French radical-party
    # manifestos in 2012.
    id_ches == 603 & id_manifesto == 31421 ~ NA,

    #Croatia (3113 = HSP-AS, 2009 splinter of HSP): its self-reported cmp_id
    # 81713 is the PARENT party's code (81713 = HSP = CHES 3109, confirmed by
    # crosswalk + HSP's own cmp_id); HSP-AS has no CMP code at all. The
    # link-source union imports the error — same pattern as Más País/33710.
    # Found 2026-07-11 when the unknown-conflict stop() first ran: the old
    # drop_rows silently deleted BOTH claims on (81713, 2011), which also
    # hid 3109's 2011 evaluation from the year_mismatch export.
    id_ches == 3113 & id_manifesto == 81713 ~ NA,

    #Greece Syriza
    id_ches == 403 & electionyear <=2000 ~ 34211,
    id_ches == 403 & electionyear > 2000 & electionyear <=2009 ~ 34020,
    id_ches == 403 & electionyear > 2009 ~ 34212,
    
    #Italy (842)
    id_ches ==842 & id_manifesto %in% c(32640,32903,32952) ~ NA,
    
    #Italy (849)
    id_ches ==849 & id_manifesto %in% c(32055,32090) ~ NA,
    
    #Bulgaria (2003): 80228 (1991-1994) / 80229 (1997)/  80221 (2001-2017)
    id_ches == 2003 & electionyear <=1994 ~ 80228,
    id_ches == 2003 & electionyear > 1994 & electionyear <=1997 ~ 80229,
    id_ches == 2003 & electionyear > 1997 ~ 80221,
    
    #Bulgaria (2104): 82529 (1990)/ 82523 (1992-2018)
    id_ches == 2104 & electionyear <=1990 ~ 82529,
    id_ches == 2104 & electionyear > 1990 ~ 82523,
    
    #Lithuania (2506): 88620 (1996-2004)/ 88621 (2008-2020)
    id_ches == 2506 & electionyear <=2004 ~ 88620,
    id_ches == 2506 & electionyear > 2004 ~ 88621,
    
    #Lithuania (2515): 88041 (2004)/ 88460 (2008-2016)
    id_ches == 2515 & electionyear <=2004 ~ 88041,
    id_ches == 2515 & electionyear > 2004 ~ 88460,
    
    #Slovenia (2902): 97320 (1990-2000)/ 97330 (2004-2018)
    id_ches == 2902 & electionyear <=2000 ~ 97320,
    id_ches == 2902 & electionyear > 2000 ~ 97330,
    
    #Slovenia (2903): 97321 (1996-2000)/ 97322 (2004-2018)
    id_ches == 2903 & electionyear <=2000 ~ 97321,
    id_ches == 2903 & electionyear > 2000 ~ 97322,
    
    #Croatia (3104): 81410 (1992-1999)/ 81042 (2003)
    id_ches == 3104 & electionyear <=1999 ~ 81410,
    id_ches == 3104 & electionyear > 1999 ~ 81042,
    
    #Luxembourg (3802): 23112 (1984, 1989)/ 23113 (1994 - 2013)
    id_ches == 3802 & electionyear <=1989 ~ 23112,
    id_ches == 3802 & electionyear > 1989 ~ 23113,
    
    TRUE ~ id_manifesto
  )) %>% 
    distinct() %>% 
    filter(!is.na(id_manifesto))
  
  # Remaining ambiguity: one CMP id matched to multiple CHES parties in the same year
  # Manually pick the correct CHES party for each manifesto id
  conflicts <- ches2_mixed2 %>%
    distinct(id_manifesto, electionyear, id_ches) %>%
    add_count(id_manifesto, electionyear, name = "n_claimants") %>%
    filter(n_claimants > 1)

  # DROP-list semantics (clarified 2026-07-11): known_conflicts maps each
  # conflicted manifesto code to the INCORRECT claimant, and the anti_join
  # below removes exactly those (id_manifesto, electionyear, id_ches) rows.
  #   32230: drop 850 (owner stays 838)
  #   33710 (VOX): drop 528 — CHES 528 (Más País) carries cmp_id 33710 as a
  #     data-entry error (its correct code 33230 comes from the crosswalk);
  #     the link-source union imports that error and this rule removes it,
  #     leaving 527 (Vox) as the owner.
  #   (31421 no longer conflicts: the erroneous 603 link is removed in 4c
  #    above, so 622 is its only claimant.)
  known_conflicts <- tribble(
    ~id_manifesto, ~drop_id_ches,
    32230,         850,
    33710,         528
  )

  # Any conflict outside the known list must STOP the run: previously such
  # rows all stayed in the drop list, so the anti_join deleted EVERY claimant
  # — the label vanished silently instead of tripping the duplicate guard
  # (external review 2026-07-11).
  unexpected_conflicts <- conflicts %>%
    filter(!id_manifesto %in% known_conflicts$id_manifesto)
  if (nrow(unexpected_conflicts) > 0) {
    print(unexpected_conflicts)
    stop("New CMP-code conflicts (one manifesto claimed by multiple CHES parties). ",
         "Resolve them in 4c or add them to known_conflicts before continuing.")
  }

  drop_rows <- conflicts %>%
    inner_join(known_conflicts, by = "id_manifesto") %>%
    filter(id_ches == drop_id_ches) %>%
    dplyr::select(id_manifesto, electionyear, id_ches)

  # Remove the incorrect CHES matches
  ches2_mixed3 <- ches2_mixed2 %>%
    anti_join(drop_rows, by = c("id_manifesto", "electionyear", "id_ches"))

  # Post-resolution guard: after the drop list every (manifesto, year) must
  # have exactly one claimant left — a 3-way conflict where the drop rule
  # removes only one side would otherwise still average different parties.
  unresolved_mixed <- ches2_mixed3 %>%
    distinct(id_manifesto, electionyear, id_ches) %>%
    count(id_manifesto, electionyear, name = "n_ches") %>%
    filter(n_ches > 1)
  if (nrow(unresolved_mixed) > 0) {
    print(unresolved_mixed)
    stop("Some manifesto-election keys still map to multiple CHES parties after drop_rows.")
  }

  # The mixed branch can also carry >1 CHES wave per (id_manifesto, electionyear);
  # apply the same two resolution strategies as 4b so the final join stays
  # many-to-one. (Previously the unresolved mixed rows were bound into BOTH
  # variants, so match_avg was not actually averaged for these parties and a
  # multi-wave case would have duplicated manifesto rows in the output.)
  mixed_num_vars   <- intersect(eu_vars, names(ches2_mixed3))
  mixed_other_vars <- setdiff(names(ches2_mixed3),
                              c("id_manifesto", "electionyear", mixed_num_vars))

  ches2_mixed3_close <- ches2_mixed3 %>%
    group_by(id_manifesto, electionyear) %>%
    arrange(abs(year - electionyear), year, .by_group = TRUE) %>%
    slice(1) %>%
    ungroup()

  ches2_mixed3_avg <- ches2_mixed3 %>%
    group_by(id_manifesto, electionyear) %>%
    summarise(
      across(
        .cols = all_of(mixed_num_vars),
        .fns = safe_mean
      ),
      across(
        .cols = all_of(mixed_other_vars),
        .fns  = ~ {
          vals <- unique(na.omit(.x))
          if (length(vals) == 1) vals else NA
        }
      ),
      .groups = "drop"
    )

  # --- 4d. Combine all resolved CHES data and join with manifesto base ---
  ches2_final1 <- bind_rows(ches2_one1, ches2_mixed3_close)  # closest CHES wave
  ches2_final2 <- bind_rows(ches2_one2, ches2_mixed3_avg)    # averaged CHES scores

  # Guard: the CHES side of the joins below must be unique on
  # (id_manifesto, electionyear), otherwise manifesto rows (and hence train
  # samples) silently duplicate. Print offenders before the join errors so new
  # ambiguities from a crosswalk/CHES update can be added to the fixes in 4c.
  for (nm in c("ches2_final1", "ches2_final2")) {
    dup_keys <- get(nm) %>% count(id_manifesto, electionyear) %>% filter(n > 1)
    if (nrow(dup_keys) > 0) {
      print(dup_keys)
      stop(nm, " has duplicate (id_manifesto, electionyear) keys; ",
           "resolve them in section 4c before continuing.")
    }
  }
  
  # Build manifesto base with only the columns needed for downstream Python scripts
  # Left join keeps ALL manifestos: matched ones become train set, unmatched (NA) become test set
  # countryname (CMP side) is present for EVERY manifesto; the CHES-side
  # country_std only exists on labeled rows, so downstream country grouping
  # (BoW country mode, predict-time country splits) must use countryname.
  manifesto_base <- manifesto_with_text %>%
    dplyr::select(
      id_manifesto = party, countryname, date, electionyear,
      manifesto_id = id, language, language_norm, text
    )

  # match_close: CHES evaluation closest in time to each election
  # relationship = "many-to-one": errors loudly if the CHES side ever has
  # duplicate join keys (the old pipeline had a one-to-one guard; this restores it)
  # na_matches = "never": an NA key on either side must never join to an NA
  # key on the other (dplyr's default would match NA to NA).
  match_close <- manifesto_base %>%
    left_join(ches2_final1, by = c("id_manifesto", "electionyear"),
              relationship = "many-to-one", na_matches = "never") %>%
    dplyr::select(-any_of("check"))
  # match_avg: CHES evaluations averaged across waves for each election
  match_avg <- manifesto_base %>%
    left_join(ches2_final2, by = c("id_manifesto", "electionyear"),
              relationship = "many-to-one", na_matches = "never") %>%
    dplyr::select(-any_of("check"))

  # Final shape guards: attaching labels must never change the corpus, and
  # manifesto_id is the document key downstream — enforce uniqueness here.
  stopifnot(
    nrow(match_close) == nrow(manifesto_base),
    nrow(match_avg)   == nrow(manifesto_base),
    !anyDuplicated(match_close$manifesto_id),
    !anyDuplicated(match_avg$manifesto_id)
  )

  # Diagnostics: labeled rows without usable text are silently dropped by the
  # downstream feature scripts; surface the loss here instead.
  n_labeled <- sum(!is.na(match_close$id_ches))
  n_labeled_notext <- sum(!is.na(match_close$id_ches) &
                            (is.na(match_close$text) | !nzchar(match_close$text)))
  message(sprintf("match_close: %d labeled rows, of which %d have no text (%.1f%%).",
                  n_labeled, n_labeled_notext, 100 * n_labeled_notext / max(n_labeled, 1)))

  # CHES parties whose CMP id never matches a manifesto row (election year
  # outside CMP coverage, e.g. Norway 2021): exported together with the
  # no_cmp_link cases as hand-review candidates for the supplement file.
  # A multi-code party's EVALUATION counts as matched if ANY of its codes
  # matched that year — without the second anti_join below, the failing edges
  # of already-matched evaluations flooded the export (e.g. PDS 1998 matched
  # via 41221, but its 41223 edge failed and got exported; 8 of 12 rows in
  # the first hand-review round were such false positives — found 2026-07-11).
  matched_keys <- manifesto_base %>% distinct(id_manifesto, electionyear)
  matched_evals <- ches2_final1 %>%
    semi_join(matched_keys, by = c("id_manifesto", "electionyear")) %>%
    distinct(id_ches, electionyear)
  ches_year_mismatch <- ches2_final1 %>%
    anti_join(matched_keys, by = c("id_manifesto", "electionyear")) %>%
    anti_join(matched_evals, by = c("id_ches", "electionyear")) %>%
    distinct(id_ches, country_std, party, id_manifesto, electionyear) %>%
    group_by(id_ches, country_std, party) %>%
    summarise(electionyears = paste(sort(unique(electionyear)), collapse = "|"),
              id_manifesto = paste(sort(unique(id_manifesto)), collapse = "|"),
              .groups = "drop") %>%
    mutate(reason = "year_mismatch")

  # Parties whose ONLY link(s) were removed by the manual 4c/drop rules
  # (e.g. HSP-AS 3113, whose sole cmp_id was the parent party's code) would
  # otherwise vanish from this report: ches_unlinked is computed BEFORE 4c.
  ches_link_removed <- ches2 %>%
    filter(!id_ches %in% unique(ches2_final1$id_ches)) %>%
    distinct(id_ches, country_std, party, electionyear) %>%
    group_by(id_ches, country_std, party) %>%
    summarise(electionyears = paste(sort(unique(electionyear)), collapse = "|"),
              .groups = "drop") %>%
    mutate(reason = "link_removed_manual")

  cmp_unmatched_report <- bind_rows(
    ches_unlinked %>% mutate(id_manifesto = NA_character_),
    ches_link_removed %>% mutate(id_manifesto = NA_character_),
    ches_year_mismatch
  )
  write.csv(cmp_unmatched_report,
            here("Data", "Processed", "cmp_unmatched_ches_parties.csv"),
            row.names = FALSE, fileEncoding = "UTF-8")
  message(sprintf(
    "Unmatched CHES parties exported: %d no_cmp_link, %d link_removed_manual, %d year_mismatch -> Data/Processed/cmp_unmatched_ches_parties.csv",
    nrow(ches_unlinked), nrow(ches_link_removed), nrow(ches_year_mismatch)))

  # Ensure UTF-8 encoding for Python compatibility (belt-and-braces: text was
  # already converted on manifesto_with_text; this second pass is idempotent)
  if ("text" %in% names(match_close)) {
    match_close$text <- iconv_utf8(match_close$text, "match_close")
  }
  if ("text" %in% names(match_avg)) {
    match_avg$text <- iconv_utf8(match_avg$text, "match_avg")
  }

#########################################
# 5. Create Root Data
#########################################
  # Save final datasets in two formats:
  #   - root_datasets.rds (R list with match_close + match_avg)
  #   - match_close.csv / match_avg.csv (for Python scripts)
  root_data_all_list <- list(
    match_close = match_close,
    match_avg = match_avg
  )
  saveRDS(root_data_all_list, here("Data", "Processed", "root_datasets.rds"))
  
  # Language inventory: 42 language labels + NA; all mapped to ISO codes except
  # bosnian-cyrillic (1 doc) and montenegrin (43 docs) — both unlabeled
  # prediction targets, mapping deferred (see CLAUDE.md part 16). The
  # unmapped-language diagnostic in section 2 prints the live list each run.
  #For python
  write.csv(match_close,
            here("Data", "Processed", "match_close.csv"),
            row.names = FALSE,
            fileEncoding = "UTF-8")
  write.csv(match_avg,
            here("Data", "Processed", "match_avg.csv"),
            row.names = FALSE,
            fileEncoding = "UTF-8")
