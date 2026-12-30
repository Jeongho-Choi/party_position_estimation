###############################################################################
# Title: Build the CHES source stack for party position estimation
# Author: Jeongho Choi
#
# Stacks:
#   (a) the 1999-2024 CHES trend file (harmonized variables, incl. cmp_id and
#       electionyear), plus
#   (b) a ROW-LEVEL wave-file supplement: every (party_id, survey year)
#       evaluation that appears in any wave file but not in the trend file
#       (author decision 2026-07-11: training data is the binding constraint,
#       so nothing that appears anywhere is discarded). In practice this
#       recovers TR/NO/CH/IS (2010+), parties the trend dropped within covered
#       countries, and the entire 2017 flash wave.
#   For OVERLAPPING (party_id, year) keys the trend file is authoritative and
#   the wave row is not used (measured 2026-07-11: patching trend NAs from
#   wave values would recover only 5 cells in total — forgone; wave values on
#   overlaps can also sit on pre-harmonization scales, see below).
#
# electionyear: the 2017 and 2024 files carry their own electionyear column,
# which is always used when present. The other waves carry none; it is
# derived as the most recent CMP election year <= the wave year (what CHES
# vote/seat shares refer to), so the exact (id_manifesto, electionyear) join
# in mk_root_data.R can actually match.
#
# Scale harmonization: the trend file RESCALED some variables relative to the
# raw wave files (e.g., eu_salience 1999 is 1-5 and 2010 is 1-4 in the waves
# but 0-10 in the trend). Supplement rows are mapped onto the trend scale via
# an affine fit estimated on the parties that overlap with the trend
# (r^2 > 0.99 required); waves without overlap are range-checked instead.
#
# Naming drift between wave files and the trend file is harmonized via
# wave_rename_map (all pairs value-verified at r = 1.0000 on shared parties).
# Transition files can carry BOTH spellings with the values in either column;
# the rename step coalesces them and stops on conflicting values.
#
# Column-order contract (relied on downstream):
#   - R (mk_root_data.R 4b) averages the columns between eu_position and
#     eu_russia.
#   - Python feature scripts derive the target list positionally as the
#     columns between eu_position and eu_russia in ches_combine.csv.
#   TARGET_COLS below is the EXPLICIT whitelist (eu_position first,
#   eu_russia last); unclassified columns abort the run rather than leaking
#   into the target block.
#
# Outputs:
#   - Data/Processed/ches_stack.rds   (read by mk_root_data.R)
#   - Data/Processed/ches_combine.csv (read by the Python feature scripts)
###############################################################################

rm(list = ls())

# Under a C locale (e.g. nohup/cron/SGE shells) iconv(from = "") below treats
# every non-ASCII byte as unconvertible and STRIPS it from party names —
# data-destroying, not just cosmetic. Force UTF-8 or refuse to run
# (same guard as mk_root_data.R / mk_quasi_sentences.R).
if (!grepl("UTF-8", Sys.getlocale("LC_CTYPE"))) {
  Sys.setlocale("LC_ALL", "en_US.UTF-8")
  if (!grepl("UTF-8", Sys.getlocale("LC_CTYPE")))
    stop("Non-UTF-8 locale (", Sys.getlocale("LC_CTYPE"),
         ") and en_US.UTF-8 unavailable; run with LC_ALL=en_US.UTF-8.")
}

library(pacman)
p_load(tidyverse, here, rio, lubridate)

CHES_DIR <- here("Data", "Raw", "ches")
TREND_FILE <- file.path(CHES_DIR, "1999_2024_CHES_EU.csv")

# ALL wave files are listed and ALL are processed (comprehensive-first: no
# file is excluded up front; string country codes and 2002's part_id column
# are normalized in the loop). The supplement then keeps every (party_id,
# survey year) row NOT already in the trend file.
WAVE_FILES <- c(
  "1999" = file.path(CHES_DIR, "1999_CHES_dataset_means.csv"),
  "2002" = file.path(CHES_DIR, "2002_CHES_dataset_means.csv"),
  "2006" = file.path(CHES_DIR, "2006_CHES_dataset_means.csv"),
  "2010" = file.path(CHES_DIR, "2010_CHES_dataset_means.csv"),
  "2014" = file.path(CHES_DIR, "2014_CHES_dataset_means.csv"),
  "2017" = file.path(CHES_DIR, "2017_CHES_dataset_means.csv"),
  "2019" = file.path(CHES_DIR, "2019_CHES_dataset_means.csv"),
  "2024" = file.path(CHES_DIR, "2024_CHES_dataset_means.csv")
)

# Comprehensive-first also means the file LIST cannot rot: a CHES csv sitting
# in the directory but absent from WAVE_FILES (e.g. a future 2028 wave) must
# abort the run instead of being silently ignored.
ches_csvs <- list.files(CHES_DIR, pattern = "\\.csv$", full.names = TRUE)
unlisted <- setdiff(ches_csvs, c(TREND_FILE, unname(WAVE_FILES)))
if (length(unlisted) > 0) {
  stop("CHES csv file(s) not listed in WAVE_FILES/TREND_FILE — add them deliberately: ",
       paste(basename(unlisted), collapse = ", "))
}

# CHES numeric country code -> standard English country name
# (same map as Common_data/code/party_link.R)
ches_country_map <- c(
  "1" = "Belgium",        "2" = "Denmark",     "3" = "Germany",
  "4" = "Greece",         "5" = "Spain",       "6" = "France",
  "7" = "Ireland",        "8" = "Italy",       "10" = "Netherlands",
  "11" = "United Kingdom","12" = "Portugal",   "13" = "Austria",
  "14" = "Finland",       "16" = "Sweden",     "20" = "Bulgaria",
  "21" = "Czech Republic","22" = "Estonia",    "23" = "Hungary",
  "24" = "Latvia",        "25" = "Lithuania",  "26" = "Poland",
  "27" = "Romania",       "28" = "Slovakia",   "29" = "Slovenia",
  "31" = "Croatia",       "34" = "Turkey",     "35" = "Norway",
  "36" = "Switzerland",   "37" = "Malta",      "38" = "Luxembourg",
  "40" = "Cyprus",        "45" = "Iceland"
)

# Wave-file variable names -> trend-file names.
# All mappings VERIFIED empirically (2026-07-11): each pair correlates at
# r = 1.0000 on the parties shared with the trend file. (2010's
# immasylum_salience was checked too: r=0.94 vs immigrate_salience — a
# DIFFERENT item, correctly left unmapped.)
wave_rename_map <- c(
  anti_islam           = "anti_islam_rhetoric",   # 2019/2024
  people_v_elite       = "people_vs_elite",       # 2019/2024
  anti_elite_salience  = "antielite_salience",    # 2019/2024
  environment_salience = "enviro_salience",       # 2024
  position             = "eu_position",           # 1999/2002/2010/2017
  religious_principle  = "religious_principles",  # 2010/2014
  immigra_salience     = "immigrate_salience",    # 2010/2017
  # 1999 wave: EU policy items without the eu_ prefix
  salience1            = "eu_salience",
  dissent1             = "eu_dissent",
  ep                   = "eu_ep",
  fiscal               = "eu_fiscal",
  employ               = "eu_employ",
  cohesion             = "eu_cohesion",
  environ              = "eu_environ",
  asylum               = "eu_asylum",
  foreign              = "eu_foreign"
)

# Columns whose type varies across CHES files (integer vs character); coerce
# to character everywhere so bind_rows doesn't fail. None are Stage-2 targets.
TYPE_UNSTABLE <- c("mip_one", "mip_two", "mip_three", "chesversion", "family", "govt")

# Wave-only columns KNOWN to be dropped by the trend-schema select (audited
# 2026-07-11/12, changelog part 8 + full enumeration). Categories:
#   - uncertainty/std columns (*_sd, std_*), expert counts, party-name text
#   - EU accession-requirement items (eu_*_req*/eu_good_gov/eu_googov_require)
#   - 2017 galtan_new*/lrecon_clear/galtan_clear; empty multiculture* shells;
#     eu_budget (2017 carries the DATA under trend-named eu_budgets — verified)
#   - 2010 immasylum_salience (r=0.94 vs immigrate_salience — different item)
#   - party-family and country dummy columns (1999/2002/2006)
#   - 2002/2006 short-named policy items (dereg, redist, civlib, ...): NOT
#     value-verified against trend targets, but both waves currently
#     contribute ZERO supplement rows so nothing is lost; re-audit before
#     trusting if either wave ever starts contributing.
# Anything dropped that is NOT on this list aborts the run (a future wave
# could carry a renamed target that belongs in wave_rename_map).
KNOWN_WAVE_ONLY_COLS <- c(
  "expert", "experts", "future", "pro_anti", "cname", "party_name",
  "partyname1", "partyname2", "country_abb", "vote1", "var00001",
  "intgroup", "epgroup", "govt1", "govt2", "govt3", "lr_gen",
  "std_position", "std_salience2", "std_dissent3", "std_lrgen", "std_lrecon",
  "std_galtan", "eu_position_sd", "lrgen_sd", "lrecon_sd", "galtan_sd",
  "eu_econ_req", "eu_pol_req", "eu_good_gov",
  "eu_econ_require", "eu_political_require", "eu_googov_require",
  "immasylum_salience", "lrecon_clear", "galtan_clear", "galtan_new",
  "galtan_new_clear", "galtan_new_salience", "eu_budget",
  "multiculture", "multiculture_salience", "multiculture_dissent",
  "salience2", "dissent2", "dissent3", "dissep", "dissintm", "dissempl",
  "dissagri", "disscohe", "dissenv", "dissasyl", "dissenlw", "dissenle",
  "intmark", "agri", "enlargw", "enlarge", "benefit", "turkey",
  "pubserv", "pubserv_sal", "dereg", "dereg_sal", "redist", "redist_sal",
  "civlib", "civlib_sal", "lifestyle", "lifestyle_sal", "religion",
  "religion_sal", "immig", "immig_sal", "multicult", "multicult_sal",
  "urban", "urban_sal", "cosmo", "cosmo_sal", "decentral", "decentral_sal",
  "us_sal", "minor", "minor_sal",
  "radrt", "con", "lib", "cd", "soc", "radleft", "green", "reg", "confess",
  "agrarian", "nofamily",
  "aus", "be", "bel", "dk", "esp", "est", "fin", "fl", "fr", "ger", "gr",
  "hung", "irl", "it", "lat", "lith", "nl", "pol", "por", "rom", "slovak",
  "sloven", "sv", "sw", "uk", "wall", "bul", "czech"
)
stabilize_types <- function(df) {
  df %>% mutate(across(any_of(TYPE_UNSTABLE), as.character))
}

# EXPLICIT target whitelist (the downstream contract: eu_position FIRST,
# eu_russia LAST). A new column appearing in a future trend file will abort
# the run via the unclassified-column check instead of silently becoming a
# Stage-1 target.
TARGET_COLS <- c(
  "eu_position", "lrgen", "lrecon", "lrecon_salience", "lrecon_dissent",
  "lrecon_blur", "galtan", "galtan_salience", "galtan_dissent", "galtan_blur",
  "eu_salience", "eu_dissent", "eu_blur", "spendvtax", "spendvtax_salience",
  "deregulation", "dereg_salience", "redistribution", "redist_salience",
  "econ_interven", "civlib_laworder", "civlib_salience", "sociallifestyle",
  "social_salience", "womens_rights", "lgbtq_rights", "samesex_marriage",
  "religious_principles", "relig_salience", "immigrate_policy",
  "immigrate_salience", "immigrate_dissent", "multiculturalism",
  "multicult_salience", "multicult_dissent", "nationalism",
  "nationalism_salience", "ethnic_minorities", "ethnic_salience",
  "urban_rural", "urban_salience", "environment", "enviro_salience",
  "climate_change", "climate_change_salience", "protectionism", "regions",
  "region_salience", "international_security", "international_salience",
  "us", "us_salience", "eu_benefit", "eu_ep", "eu_fiscal", "eu_intmark",
  "eu_employ", "eu_budgets", "eu_agri", "eu_cohesion", "eu_environ",
  "eu_asylum", "eu_foreign", "eu_turkey", "russian_interference",
  "anti_islam_rhetoric", "people_vs_elite", "antielite_salience",
  "corrupt_salience", "members_vs_leadership", "executive_power",
  "judicial_independence", "eu_russia"
)

META_COLS <- c("year", "country", "country_std", "eastwest", "eumember",
               "party_id", "party", "cmp_id", "vote", "seat", "electionyear",
               "epvote", "family", "govt")
TAIL_COLS <- c("mip_one", "mip_two", "mip_three", "chesversion")

# The whole supplement logic relies on (party_id, year) being complete and
# unique — enforce it for the trend and every wave.
check_party_year_key <- function(df, label) {
  n_missing <- sum(is.na(df$party_id) | is.na(df$year))
  if (n_missing > 0) {
    stop(sprintf("%s has %d rows with missing party_id or year", label, n_missing))
  }
  dups <- df %>% count(party_id, year) %>% filter(n > 1)
  if (nrow(dups) > 0) {
    stop(sprintf("%s has %d duplicated (party_id, year) keys, e.g. %s",
                 label, nrow(dups),
                 paste(head(paste0(dups$party_id, "/", dups$year), 5), collapse = ", ")))
  }
  invisible(df)
}

# ---- (a) Trend file --------------------------------------------------------
trend <- import(TREND_FILE) %>%
  stabilize_types() %>%
  mutate(
    party_id     = as.numeric(party_id),
    year         = as.numeric(year),
    electionyear = as.numeric(electionyear),
    country      = as.numeric(country),
    country_std  = unname(ches_country_map[as.character(country)])
  )
check_party_year_key(trend, "Trend file")

unmapped <- trend %>% filter(is.na(country_std)) %>% distinct(country)
if (nrow(unmapped) > 0) {
  warning("Trend file has unmapped country code(s): ",
          paste(unmapped$country, collapse = ", "))
}

# ---- (b) Wave-file supplement ----------------------------------------------
# CMP election calendar per country (for the electionyear derivation).
# DELIBERATELY read from the same local CSV that mk_root_data.R joins against
# (NOT via manifestoR/mp_maindataset, considered 2026-07-11): the derived
# electionyears must match that join's keys exactly, and the API returns the
# LATEST dataset version — a silent calendar/join version skew would produce
# unmatched supplement rows. To upgrade CMP versions, swap the CSV here and
# in mk_root_data.R together.
cmp_raw <- import(
  here("Data", "Raw", "MPDataset_MPDS2025a.csv")
) %>%
  rename(edate_raw = edate) %>%
  mutate(
    edate = lubridate::dmy(edate_raw),
    electionyear = lubridate::year(edate)
  )

bad_cmp_dates <- cmp_raw %>%
  filter(!is.na(edate_raw), is.na(edate))

if (nrow(bad_cmp_dates) > 0) {
  print(
    bad_cmp_dates %>%
      distinct(countryname, party, edate_raw)
  )
  stop("Some CMP election dates could not be parsed.")
}

cmp_elections <- cmp_raw %>%
  distinct(countryname, electionyear) %>%
  filter(!is.na(electionyear))

# VALIDATED 2026-07-11 against the 1,196 trend rows (1999-2019) that carry
# CHES's official electionyear: this rule reproduces it at 97.5-100% per wave.
# The only mismatch patterns are (a) fieldwork slipping into the next calendar
# year (Latvia 2010 -> official 2011) and (b) CMP calendar gaps (Luxembourg
# 2018 missing from MPDS2025a) — neither occurs among the supplement rows this
# rule is actually applied to (2017/2024 use their own electionyear column).
nearest_prior_election <- function(country_name, wave_year) {
  yrs <- cmp_elections$electionyear[cmp_elections$countryname == country_name]
  yrs <- yrs[yrs <= wave_year]
  if (length(yrs) == 0) NA_real_ else max(yrs)
}

supp_list <- list()
for (wave_year in names(WAVE_FILES)) {
  w <- import(WAVE_FILES[[wave_year]])

  # Comprehensive-first normalization: EVERY wave enters the same scan; no
  # file is excluded on format grounds. 2002 names the id column part_id;
  # string country codes are recovered row-wise via the CHES convention
  # party_id = country_code*100 + nn (verified 2026-07-11: 100% consistent
  # with `country` in the numeric waves, 1:1 with string codes, 0 conflicts).
  if (!"party_id" %in% names(w) && "part_id" %in% names(w)) {
    w <- w %>% rename(party_id = part_id)
  }
  if (!"party_id" %in% names(w)) {
    stop(sprintf(
      "Wave %s: no party_id/part_id column — normalize it deliberately (comprehensive-first: no file may be silently skipped)",
      wave_year))
  }
  w$party_id <- as.numeric(w$party_id)
  country_num <- suppressWarnings(as.numeric(w$country))
  country_num <- dplyr::coalesce(country_num, w$party_id %/% 100)
  if (anyNA(country_num)) {
    stop(sprintf("Wave %s: %d rows have no recoverable country code",
                 wave_year, sum(is.na(country_num))))
  }
  w$country <- country_num
  w$year <- as.numeric(wave_year)
  check_party_year_key(w, sprintf("Wave %s", wave_year))

  # Harmonize names. Transition files can carry BOTH spellings with the data
  # in either column (2017: values under `position`, all-NA `eu_position`
  # shell; but full `multiculturalism` with empty `multiculture`). Coalesce
  # row-wise so a value on either side survives; conflicting non-NA values
  # abort the run instead of being overwritten silently.
  for (src in intersect(names(wave_rename_map), names(w))) {
    dst <- wave_rename_map[[src]]
    if (dst %in% names(w)) {
      sv <- suppressWarnings(as.numeric(w[[src]]))
      dv <- suppressWarnings(as.numeric(w[[dst]]))
      conflict <- !is.na(sv) & !is.na(dv) & abs(sv - dv) > 1e-8
      if (any(conflict)) {
        stop(sprintf("Wave %s: conflicting values between %s and %s in %d rows",
                     wave_year, src, dst, sum(conflict)))
      }
      w[[dst]] <- dplyr::coalesce(dv, sv)
      w[[src]] <- NULL
    } else {
      names(w)[names(w) == src] <- dst
    }
  }

  # Column-loss reconciliation: everything the trend-schema select below will
  # drop must be on the audited KNOWN_WAVE_ONLY_COLS list — a new/renamed
  # wave column absent from wave_rename_map would otherwise lose its data
  # with zero signal (the unclassified-column stop after stacking can only
  # protect the TREND side).
  dropped_cols <- setdiff(names(w), c(names(trend), "year"))
  new_drops <- setdiff(dropped_cols, KNOWN_WAVE_ONLY_COLS)
  if (length(new_drops) > 0) {
    stop(sprintf(
      "Wave %s: unaudited column(s) would be dropped: %s — add to wave_rename_map (if a renamed target) or KNOWN_WAVE_ONLY_COLS (if verified irrelevant)",
      wave_year, paste(new_drops, collapse = ", ")))
  }

  # ---- Scale harmonization (fit BEFORE dropping overlap rows) --------------
  # The trend file rescaled some variables relative to the raw waves
  # (verified 2026-07-11: eu_salience is 1-5 in 1999 and 1-4 in 2010 but 0-10
  # in the trend; eu_dissent 1999 likewise). Estimate an affine map
  # trend ~ wave per shared target on the overlapping parties; apply it to
  # the supplement rows when it deviates clearly from identity. Tolerances
  # (|slope-1| > 0.2 or |intercept| > 0.5, r^2 > 0.99) separate true rescales
  # (slopes 2.5-3.3) from minor data revisions (slopes 0.95-1.01).
  shared_targets <- intersect(names(w), TARGET_COLS)
  ov <- inner_join(
    w %>% dplyr::select(party_id, year, all_of(shared_targets)),
    trend %>% dplyr::select(party_id, year, all_of(shared_targets)),
    by = c("party_id", "year"), suffix = c(".w", ".t")
  )
  # Range check (used wherever no reliable affine fit exists): a wave column
  # confined to the bottom half of the trend scale suggests an undetectable
  # rescale -> abort for review.
  range_check <- function(v) {
    wv <- suppressWarnings(as.numeric(w[[v]]))
    tv <- suppressWarnings(as.numeric(trend[[v]]))
    if (sum(!is.na(wv)) < 10 || all(is.na(tv))) return(invisible(NULL))
    if (max(wv, na.rm = TRUE) < 0.55 * max(tv, na.rm = TRUE) &&
        max(tv, na.rm = TRUE) >= 5) {
      stop(sprintf(
        "Wave %s: %s range [%.1f, %.1f] vs trend [%.1f, %.1f] — suspected scale mismatch (no reliable overlap fit)",
        wave_year, v, min(wv, na.rm = TRUE), max(wv, na.rm = TRUE),
        min(tv, na.rm = TRUE), max(tv, na.rm = TRUE)))
    }
    invisible(NULL)
  }

  scale_fixes <- list()
  if (nrow(ov) >= 20) {
    for (v in shared_targets) {
      wv <- suppressWarnings(as.numeric(ov[[paste0(v, ".w")]]))
      tv <- suppressWarnings(as.numeric(ov[[paste0(v, ".t")]]))
      ok <- !is.na(wv) & !is.na(tv)
      # Targets without a usable fit (too few overlap pairs, zero variance,
      # or a poor fit) fall back to the range check — previously they were
      # skipped with NO check at all (external review 2026-07-12).
      if (sum(ok) < 20 || sd(wv[ok]) == 0 || sd(tv[ok]) == 0) {
        range_check(v)
        next
      }
      # suppressWarnings: identical wave/trend columns trigger lm's benign
      # "essentially perfect fit" warning — perfection is the expected case.
      fit <- suppressWarnings(lm(tv[ok] ~ wv[ok]))
      slope <- unname(coef(fit)[2]); intercept <- unname(coef(fit)[1])
      r2 <- suppressWarnings(summary(fit)$r.squared)
      if (r2 > 0.99 && (abs(slope - 1) > 0.2 || abs(intercept) > 0.5)) {
        scale_fixes[[v]] <- c(slope = slope, intercept = intercept)
      } else if (r2 <= 0.99) {
        range_check(v)
      }
    }
  } else {
    # Insufficient overlap to estimate ANY reliable affine transformation
    # (notably the 2017 flash wave): range-check every shared target.
    for (v in shared_targets) range_check(v)
  }

  # Row-level supplement: keep wave rows absent from the trend. Overlapping
  # keys stay with the trend (authoritative; see header).
  w <- w %>%
    anti_join(trend %>% distinct(party_id, year), by = c("party_id", "year"))
  if (nrow(w) == 0) {
    message(sprintf("Wave %s: every (party, wave) row already in the trend -> nothing to supplement", wave_year))
    next
  }

  w <- w %>%
    stabilize_types() %>%
    dplyr::select(any_of(names(trend))) %>%
    mutate(country_std = unname(ches_country_map[as.character(country)]))

  # An unmapped country would cascade: country_std = NA -> electionyear
  # derivation fails -> rows permanently unmatchable. Map it deliberately.
  if (any(is.na(w$country_std))) {
    stop(sprintf("Wave %s: %d supplement rows with unmapped country code(s): %s — add to ches_country_map",
                 wave_year, sum(is.na(w$country_std)),
                 paste(unique(w$country[is.na(w$country_std)]), collapse = ", ")))
  }

  for (v in names(scale_fixes)) {
    if (!v %in% names(w)) next
    sf <- scale_fixes[[v]]
    w[[v]] <- sf[["intercept"]] + sf[["slope"]] * suppressWarnings(as.numeric(w[[v]]))
    message(sprintf("Wave %s: %s rescaled onto the trend scale (trend = %.3f + %.3f x wave)",
                    wave_year, v, sf[["intercept"]], sf[["slope"]]))
  }

  # electionyear: use the file's own column when present (2017/2024);
  # otherwise derive the most recent CMP election <= wave year, per country.
  if (!"electionyear" %in% names(w)) w$electionyear <- NA_real_
  w <- w %>%
    rowwise() %>%
    mutate(electionyear = ifelse(
      is.na(electionyear),
      nearest_prior_election(country_std, as.numeric(year)),
      electionyear
    )) %>%
    ungroup()

  message(sprintf(
    "Wave %s supplement: %d rows for %s",
    wave_year, nrow(w), paste(unique(w$country_std), collapse = ", ")
  ))
  supp_list[[wave_year]] <- w
}

supp <- bind_rows(supp_list)

# Downstream-join diagnostics: a supplement row needs electionyear (join key)
# and either a crosswalk link or cmp_id (fallback) to ever become training
# data. Report missingness; list the unmatched-by-construction rows.
message("Supplement join-key diagnostics:")
supp %>%
  summarise(
    rows = n(),
    missing_party_id = sum(is.na(party_id)),
    missing_cmp_id = if ("cmp_id" %in% names(.)) sum(is.na(cmp_id)) else NA_integer_,
    missing_electionyear = sum(is.na(electionyear))
  ) %>%
  print()
if (any(is.na(supp$electionyear))) {
  bad <- supp %>% filter(is.na(electionyear)) %>%
    distinct(country_std, party_id, year)
  warning(sum(is.na(supp$electionyear)),
          " supplement rows have no derivable electionyear and cannot be matched: ",
          paste(head(paste0(bad$country_std, "/", bad$party_id, "/", bad$year), 10), collapse = ", "))
}

# ---- Stack and arrange columns ---------------------------------------------
ches_stack <- bind_rows(trend, supp)

meta_cols <- intersect(META_COLS, names(ches_stack))
tail_cols <- intersect(TAIL_COLS, names(ches_stack))

unexpected_cols <- setdiff(names(ches_stack), c(META_COLS, TARGET_COLS, TAIL_COLS))
if (length(unexpected_cols) > 0) {
  stop("Unclassified columns in CHES stack (add to META/TARGET/TAIL lists deliberately): ",
       paste(unexpected_cols, collapse = ", "))
}
missing_targets <- setdiff(TARGET_COLS, names(ches_stack))
if (length(missing_targets) > 0) {
  stop("Missing expected target columns: ", paste(missing_targets, collapse = ", "))
}
non_numeric_targets <- TARGET_COLS[!vapply(ches_stack[TARGET_COLS], is.numeric, logical(1))]
if (length(non_numeric_targets) > 0) {
  stop("Non-numeric columns classified as targets: ",
       paste(non_numeric_targets, collapse = ", "))
}

ches_stack <- ches_stack %>% dplyr::select(all_of(c(meta_cols, TARGET_COLS, tail_cols)))

# ---- Diagnostics ------------------------------------------------------------
message(sprintf(
  "ches_stack: %d rows | years %s | %d countries | %d target columns",
  nrow(ches_stack),
  paste(range(ches_stack$year, na.rm = TRUE), collapse = "-"),
  n_distinct(ches_stack$country_std, na.rm = TRUE),
  length(TARGET_COLS)
))
supp_summary <- supp %>%
  count(country_std, year, electionyear) %>%
  as_tibble()
print(supp_summary, n = 60)

# ---- Save --------------------------------------------------------------------
# Wave CSVs carry non-UTF-8 party names; normalize all character columns so
# the CSV write is clean and Python reads it without mojibake. Diagnose how
# many cells contain unconvertible bytes before stripping them (sub = "").
char_cols <- names(ches_stack)[vapply(ches_stack, is.character, logical(1))]
n_bad_cells <- sum(vapply(char_cols, function(cc) {
  x <- ches_stack[[cc]]
  sum(is.na(iconv(x, from = "", to = "UTF-8")) & !is.na(x))
}, numeric(1)))
if (n_bad_cells > 0) {
  message(sprintf(
    "Encoding: %d character cells contain unconvertible bytes; offending bytes are stripped (sub = ''). Party names may lose characters — IDs are unaffected.",
    n_bad_cells))
}
ches_stack <- ches_stack %>%
  mutate(across(where(is.character),
                ~iconv(.x, from = "", to = "UTF-8", sub = "")))

saveRDS(ches_stack, here("Data", "Processed", "ches_stack.rds"))
write.csv(ches_stack, here("Data", "Processed", "ches_combine.csv"),
          row.names = FALSE, fileEncoding = "UTF-8")
message("Saved Data/Processed/ches_stack.rds and Data/Processed/ches_combine.csv")
