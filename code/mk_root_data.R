###############################################################################
# Title: Create Train & Test Data
# Author: Jeongho Choi
# Latest: Jan 6, 2026
################################################################################

#########################################
# 1. Set-up
#########################################
# Clear the workspace to avoid accidental reuse of objects from a prior run.
# Load all packages required for data I/O, text processing, and modeling.
rm(list=ls())


library(pacman)

p_load(
  data.table,
  quanteda,
  tidyverse,
  timeplyr,
  manifestoR,
  tm,
  mlbench,
  caret,
  glmnet,
  randomForest,
  rpart.plot,
  gbm,
  tibble,
  here,
  rio,
  countrycode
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

#########################################
# 2. Calling the manifesto data set with adding text
#########################################
# Build manifesto-level raw text, language normalization.
# Final output: in-memory manifesto_with_text (CSV saved later from match data only)
  force_refresh <- FALSE #If want to update, please set it as True (#Last update: Jan 20, 2026)
  
  #Party_manifesto
  manifesto_data<-import(here("source_data", "MPDataset_MPDS2025a.csv")) 
  manifesto_data<-manifesto_data %>% mutate(id = paste0(party, "_", date))
  manifesto_data<-manifesto_data %>% mutate(edate=dmy(edate),
                                              electionyear = year(edate))
    
  #Some parties have multiple manifesto within one year due to the occurrence of multiple elections one year
  #Pick the one that is more recent
  manifesto_data <- manifesto_data %>%
    arrange(party, edate) %>%
    group_by(party, electionyear) %>% 
    arrange(desc(edate), .by_group = TRUE) %>%
    slice(1) %>%  # pick the latest entry by edate for each group
    ungroup()
    
  mp_setapikey(here("source_data", "manifesto_apikey.txt"))
  cache_dir <- here("rm", "cached_manifesto")     # where we store cached corpora by country
  dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE) # create cache dir once if missing
    
  countries <- unique(manifesto_data$countryname)
  countries <- countries[!is.na(countries)]
  text_meta_list <- list()
    
  #To avoid calling manifesto from the server everytime it is called
    for (target_country in countries) {
      cache_file <- file.path(cache_dir, paste0("manifesto_", target_country, ".rds")) # cache path per country
      if (!force_refresh && file.exists(cache_file)) { # reuse cached corpus to avoid repeated API calls
        combined <- readRDS(cache_file) # load cached combined corpus
      } else {
        available_manifesto <- mp_availability(countryname == target_country) # list available manifestos
        if (sum(available_manifesto$manifestos) == 0) next #No manifesto available
        
        quanteda_corpus <- mp_corpus(available_manifesto) %>% # download corpus once per country
          as.data.frame(with.meta = TRUE) %>% # keep metadata for later joins
          quanteda::corpus(docid_field = "manifesto_id", unique_docnames = FALSE) # build quanteda corpus
        
        annotations_logical <- as.logical(docvars(quanteda_corpus)$annotations) # track annotated status
        
        #Collect all annotated or unannotated text
        combined <- if (any(!annotations_logical)) { # if there are unannotated docs, split them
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
  
  manifesto_with_text <- manifesto_data %>%
    left_join(text_meta_all, by = c("id" = "manifesto_id"))
  
  manifesto_with_text <- manifesto_with_text %>% 
    mutate(text_bi = if_else(!is.na(text) & nzchar(text), 1L, 0L))
  
  manifesto_with_text <- manifesto_with_text %>% mutate(language_norm = normalize_language(language))
  
  #For compatibility with python
  if ("text" %in% names(manifesto_with_text)) {
    manifesto_with_text$text <- iconv(manifesto_with_text$text, from = "", to = "UTF-8")
  }

  sum(manifesto_with_text$text_bi) # 3290
  sum(manifesto_with_text$text_bi)/nrow(manifesto_with_text) #62.89
  
#########################################
# 3. [DISABLED] Download all manifesto corpus for training local embedding models
#    - Commented out because local model training is not currently planned.
#    - Unlike Section 2, this keeps ALL manifesto duplicates per party-year
#      (no slice(1)) so every document is available for unsupervised training.
#    - Output was: source_data/manifesto_local_training.csv
#    - To re-enable, uncomment the block below.
#########################################
  # force_refresh <- FALSE #If want to update, please set it as True (#Last update: Jan 20, 2026)
  #
  # #Party_manifesto
  # manifesto_data2<-import(here("source_data", "MPDataset_MPDS2025a.csv"))
  # manifesto_data2<-manifesto_data2 %>% mutate(id = paste0(party, "_", date))
  # manifesto_data2<-manifesto_data2 %>% mutate(edate=dmy(edate),
  #                                           electionyear = year(edate))
  #
  # #Some parties have multiple manifesto within one year due to the occurrence of multiple elections one year
  # #Pick the one that is more recent
  # manifesto_data2 <- manifesto_data2 %>%
  #   arrange(party, edate) %>%
  #   group_by(party, electionyear) %>%
  #   arrange(desc(edate), .by_group = TRUE) %>%
  #   ungroup()
  #
  # mp_setapikey(here("source_data", "manifesto_apikey.txt"))
  # cache_dir <- here("rm", "cached_manifesto")     # where we store cached corpora by country
  # dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE) # create cache dir once if missing
  #
  # countries <- unique(manifesto_data2$countryname)
  # countries <- countries[!is.na(countries)]
  # text_meta_list <- list()
  #
  # #To avoid calling manifesto from the server everytime it is called
  # for (target_country in countries) {
  #   cache_file <- file.path(cache_dir, paste0("manifesto_", target_country, ".rds")) # cache path per country
  #   if (!force_refresh && file.exists(cache_file)) { # reuse cached corpus to avoid repeated API calls
  #     combined <- readRDS(cache_file) # load cached combined corpus
  #   } else {
  #     available_manifesto <- mp_availability(countryname == target_country) # list available manifestos
  #     if (sum(available_manifesto$manifestos) == 0) next #No manifesto available
  #
  #     quanteda_corpus <- mp_corpus(available_manifesto) %>% # download corpus once per country
  #       as.data.frame(with.meta = TRUE) %>% # keep metadata for later joins
  #       quanteda::corpus(docid_field = "manifesto_id", unique_docnames = FALSE) # build quanteda corpus
  #
  #     annotations_logical <- as.logical(docvars(quanteda_corpus)$annotations) # track annotated status
  #
  #     #Collect all annotated or unannotated text
  #     combined <- if (any(!annotations_logical)) { # if there are unannotated docs, split them
  #       annotated <- corpus_subset(quanteda_corpus, annotations == TRUE) # keep annotated docs
  #       unannotated <- corpus_subset(quanteda_corpus, annotations == FALSE) %>% # take unannotated docs
  #         corpus_segment(pattern = ".", valuetype = "fixed", pattern_position = "after", extract_pattern = FALSE) # segment to sentences
  #       c(annotated, unannotated) # merge both sets
  #     } else {
  #       corpus_subset(quanteda_corpus, annotations == TRUE) # keep annotated docs only
  #     }
  #
  #     combined <- corpus_group(combined, groups = id, concatenator = " ") # group by manifesto id
  #     saveRDS(combined, cache_file) # cache for reuse in other dataset variants
  #   }
  #
  #   text_meta <- docvars(combined) %>%
  #     mutate(text = as.character(combined)) %>%
  #     rename(manifesto_id = id)
  #
  #   text_meta <- text_meta %>% dplyr::select(manifesto_id, language, text)
  #
  #   text_meta_list[[length(text_meta_list) + 1]] <- text_meta
  # }
  #
  # text_meta_all <- bind_rows(text_meta_list)
  #
  # manifesto_with_text2 <- manifesto_data2 %>%
  #   left_join(text_meta_all, by = c("id" = "manifesto_id"))
  #
  # manifesto_with_text2 <- manifesto_with_text2 %>%
  #   mutate(text_bi = if_else(!is.na(text) & nzchar(text), 1L, 0L))
  #
  # manifesto_with_text2 <- manifesto_with_text2 %>% mutate(language_norm = normalize_language(language))
  #
  # #For compatibility with python
  # if ("text" %in% names(manifesto_with_text2)) {
  #   manifesto_with_text2$text <- iconv(manifesto_with_text2$text, from = "", to = "UTF-8")
  # }
  #
  # write.csv(manifesto_with_text2,
  #           here("source_data", "manifesto_local_training.csv"),
  #           row.names = FALSE,
  #           fileEncoding = "UTF-8")
  #
  # rm(list = setdiff(ls(), "manifesto_with_text"))
  
#########################################
# 4. Combine CHES and Manifesto
#########################################
  # Use the master party link to align CHES party IDs with manifesto IDs.
  # Resolve one-to-one matches automatically and handle ambiguous cases manually.
  # Create two variants: (1) closest-in-time CHES evaluations and (2) averaged CHES evaluations.
  
  # Load CHES expert survey (party-level ideological scores across multiple waves)
  # Built by code/mk_ches_stack.R: 1999-2024 trend file + wave-file supplement
  # for Turkey/Norway/Switzerland/Iceland (replaces the old 1999-2019
  # Combined_CHES_EU.rds; re-run mk_ches_stack.R first if CHES files change).
  ches_combine <- readRDS(here("source_data", "ches_stack.rds"))

  # Load master party linking table (maps CHES ↔ CMP ↔ ParlGov ↔ Partyfacts IDs)
  link <- readRDS(here("source_data", "master_party_link.rds"))
  
  #Check if the country names are well matched between CHES and Manifesto
  ches_country<-unique(ches_combine$country_std)
  mani_country<-unique(manifesto_with_text$countryname)
  length(ches_country[ches_country %in% mani_country]) #Perfectly Matched!
  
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
    tidyr::separate_rows(id_ches, sep = "\\|") %>% mutate(id_ches = as.numeric(id_ches)) %>%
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
    dplyr::select(country_std, colnames(link_ches), everything())

  # Fallback: if no manifesto ID from link table, use cmp_id from CHES itself
  ches2 <- ches2 %>% mutate(id_manifesto = case_when(
    is.na(id_manifesto) ~ as.character(cmp_id),
    TRUE ~ id_manifesto
  ))

  # --- CMP coverage supplement (manually verified, optional) -----------------
  # Mirrors the ESS-side workflow (Data_set/code/ESS + ches_umatched_fix_*).
  # APPROVAL WORKFLOW for cmp_match_suggestions.csv candidates: add one row per
  # verified link to source_data/cmp_unmatched_fix_direct.xlsx (or .csv) and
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
  # Rows with connected_cmp_id = NA stay unlinked on purpose.
  # Candidates for review are exported below to cmp_unmatched_ches_parties.csv;
  # ranked name-match suggestions come from code/suggest_cmp_matches.py.
  cmp_fix_file <- here("source_data", "cmp_unmatched_fix_direct.xlsx")
  if (!file.exists(cmp_fix_file))
    cmp_fix_file <- here("source_data", "cmp_unmatched_fix_direct.csv")
  if (file.exists(cmp_fix_file)) {
    cmp_fix <- import(cmp_fix_file)
    if (!"year_from" %in% names(cmp_fix)) cmp_fix$year_from <- NA
    if (!"year_to"   %in% names(cmp_fix)) cmp_fix$year_to   <- NA
    cmp_fix <- cmp_fix %>%
      transmute(id_ches = as.numeric(ches_party_id),
                fix_id_manifesto = suppressWarnings(as.numeric(connected_cmp_id)),
                year_from = suppressWarnings(as.numeric(year_from)),
                year_to   = suppressWarnings(as.numeric(year_to))) %>%
      filter(!is.na(id_ches), !is.na(fix_id_manifesto)) %>%
      distinct()
    n_applied <- 0
    for (i in seq_len(nrow(cmp_fix))) {
      fx <- cmp_fix[i, ]
      hit <- ches2$id_ches == fx$id_ches &
        (is.na(fx$year_from) | ches2$electionyear >= fx$year_from) &
        (is.na(fx$year_to)   | ches2$electionyear <= fx$year_to)
      hit[is.na(hit)] <- FALSE
      ches2$id_manifesto[hit] <- as.character(fx$fix_id_manifesto)
      n_applied <- n_applied + sum(hit)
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
    tidyr::separate_rows(id_manifesto, sep = "\\|") %>% mutate(id_manifesto = as.numeric(id_manifesto))

  # Three cases after expansion:
  #   (a) 1 CHES ↔ 1 CMP  → clean, no action needed
  #   (b) N CHES → 1 CMP   → ambiguous, must pick one CHES per manifesto
  #   (c) 1 CHES → N CMP   → party changed CMP codes over time, resolve by year range

  # Identify clean one-to-one pairs by collapsing and checking for pipes
  check <- ches2 %>% dplyr::select(colnames(link)) %>%
    group_by(id_manifesto) %>%
    summarise(id_ches = paste(unique(id_ches), collapse = "|"), .groups = "drop")

  check <- check %>%
    group_by(id_ches) %>%
    summarise(id_manifesto = paste(unique(id_manifesto), collapse = "|"), .groups = "drop")

  check2 <- check %>% mutate(multiple  = grepl(pattern = "\\|", id_ches),
                             multiple2 = grepl(pattern = "\\|", id_manifesto)) %>%
    filter(multiple==FALSE, multiple2==FALSE) %>% dplyr::select(-multiple, -multiple2)

  # Verify no duplicates in clean set
  sum(duplicated(check2$id_ches))
  sum(duplicated(check2$id_manifesto))

  # Split into clean (one-to-one) and ambiguous (mixed) sets
  ches2_one   <- ches2 %>% filter(id_manifesto %in% check2$id_manifesto, id_ches %in% check2$id_ches)
  ches2_mixed <- anti_join(ches2, ches2_one, by = c("id_manifesto", "id_ches"))
  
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

  # Approach 2: average numeric CHES variables, keep non-numeric only if unanimous
  eu_vars <- names(ches2_one_multi)[
    which(names(ches2_one_multi) == "eu_position"):
      which(names(ches2_one_multi) == "eu_russia")
  ]
  eu_vars2 <- setdiff(names(ches2_one_multi), c("id_ches", "electionyear", eu_vars))

  ches2_one_multi2 <- ches2_one_multi %>%
    group_by(id_ches, electionyear) %>%
    summarise(
      across(
        .cols = all_of(eu_vars),
        .fns = ~mean(.x, na.rm = TRUE)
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
  check <- ches2_mixed %>% group_by(id_manifesto, id_ches) %>% summarise(freq = n(), .groups = "drop") %>% distinct()
  unique(check$id_ches)
  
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
  check <- ches2_mixed2 %>% group_by(id_manifesto, electionyear) %>%
    summarise(id_ches = paste0(unique(id_ches), collapse = "|"), .groups = "drop") %>% distinct()

  drop_rows <- check %>%
    filter(grepl("\\|", id_ches))

  # Manual resolution: 31421 → CHES 622, 32230 → CHES 850
  drop_rows <- drop_rows %>%
    tidyr::separate_rows(id_ches, sep = "\\|") %>%
    mutate(id_ches = case_when(
      id_manifesto == 31421 ~ "622",
      id_manifesto == 32230 ~ "850",
      TRUE ~ id_ches
    )) %>% mutate(id_ches = as.numeric(id_ches)) %>% distinct()

  # Remove the incorrect CHES matches
  ches2_mixed3 <- ches2_mixed2 %>%
    anti_join(drop_rows, by = c("id_manifesto", "electionyear", "id_ches"))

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
        .fns = ~mean(.x, na.rm = TRUE)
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
      warning(nm, " has duplicate (id_manifesto, electionyear) keys; ",
              "resolve them in section 4c before trusting the outputs.")
    }
  }
  
  # Build manifesto base with only the columns needed for downstream Python scripts
  # Left join keeps ALL manifestos: matched ones become train set, unmatched (NA) become test set
  manifesto_base <- manifesto_with_text %>%
    dplyr::select(
      id_manifesto = party, date, electionyear,
      manifesto_id = id, language, language_norm, text
    )

  # match_close: CHES evaluation closest in time to each election
  # relationship = "many-to-one": errors loudly if the CHES side ever has
  # duplicate join keys (the old pipeline had a one-to-one guard; this restores it)
  match_close <- manifesto_base %>%
    left_join(ches2_final1, by = c("id_manifesto", "electionyear"),
              relationship = "many-to-one") %>%
    dplyr::select(-any_of("check"))
  # match_avg: CHES evaluations averaged across waves for each election
  match_avg <- manifesto_base %>%
    left_join(ches2_final2, by = c("id_manifesto", "electionyear"),
              relationship = "many-to-one") %>%
    dplyr::select(-any_of("check"))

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
  matched_keys <- manifesto_base %>% distinct(id_manifesto, electionyear)
  ches_year_mismatch <- ches2_final1 %>%
    anti_join(matched_keys, by = c("id_manifesto", "electionyear")) %>%
    distinct(id_ches, country_std, party, id_manifesto, electionyear) %>%
    group_by(id_ches, country_std, party) %>%
    summarise(electionyears = paste(sort(unique(electionyear)), collapse = "|"),
              id_manifesto = paste(sort(unique(id_manifesto)), collapse = "|"),
              .groups = "drop") %>%
    mutate(reason = "year_mismatch")

  cmp_unmatched_report <- bind_rows(
    ches_unlinked %>% mutate(id_manifesto = NA_character_),
    ches_year_mismatch
  )
  write.csv(cmp_unmatched_report,
            here("source_data", "cmp_unmatched_ches_parties.csv"),
            row.names = FALSE, fileEncoding = "UTF-8")
  message(sprintf(
    "Unmatched CHES parties exported: %d no_cmp_link, %d year_mismatch -> source_data/cmp_unmatched_ches_parties.csv",
    nrow(ches_unlinked), nrow(ches_year_mismatch)))

  # Ensure UTF-8 encoding for Python compatibility
  if ("text" %in% names(match_close)) {
    match_close$text <- iconv(match_close$text, from = "", to = "UTF-8")
  }
  if ("text" %in% names(match_avg)) {
    match_avg$text <- iconv(match_avg$text, from = "", to = "UTF-8")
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
  saveRDS(root_data_all_list, here("source_data", "root_datasets.rds"))
  
  #List of languages for manifesto
  # >   unique(match_close$language)
  # [1] "swedish"          NA                 "norwegian"        "danish"          
  # [5] "finnish"          "icelandic"        "french"           "dutch"           
  # [9] "german"           "english"          "italian"          "spanish"         
  # [13] "catalan"          "galician"         "greek"            "portuguese"      
  # [17] "maltese"          "japanese"         "hebrew"           "turkish"         
  # [21] "albanian"         "armenian"         "bosnian"          "serbian-cyrillic"
  # [25] "bosnian-cyrillic" "serbian-latin"    "croatian"         "bulgarian"       
  # [29] "czech"            "estonian"         "georgian"         "hungarian"       
  # [33] "latvian"          "lithuanian"       "macedonian"       "romanian"        
  # [37] "montenegrin"      "polish"           "russian"          "slovak"          
  # [41] "slovenian"        "ukrainian"        "korean"          
  # >   unique(match_close$language_norm)
  # [1] "sv"               NA                 "no"               "da"              
  # [5] "fi"               "is"               "fr"               "nl"              
  # [9] "de"               "en"               "it"               "es"              
  # [13] "ca"               "gl"               "el"               "pt"              
  # [17] "mt"               "ja"               "he"               "tr"              
  # [21] "sq"               "hy"               "bs"               "sr"              
  # [25] "bosnian-cyrillic" "hr"               "bg"               "cs"              
  # [29] "et"               "ka"               "hu"               "lv"              
  # [33] "lt"               "mk"               "ro"               "montenegrin"     
  # [37] "pl"               "ru"               "sk"               "sl"              
  # [41] "uk"               "ko"              

  #For python
  write.csv(match_close,
            here("source_data", "match_close.csv"),
            row.names = FALSE,
            fileEncoding = "UTF-8")
  write.csv(match_avg,
            here("source_data", "match_avg.csv"),
            row.names = FALSE,
            fileEncoding = "UTF-8")
