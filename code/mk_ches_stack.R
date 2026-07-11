###############################################################################
# Title: Build the CHES source stack for party position estimation
# Author: Jeongho Choi
#
# Replaces source_data/Combined_CHES_EU.rds (1999-2019) as the CHES source.
# Stacks:
#   (a) the 1999-2024 CHES trend file (harmonized variables, incl. cmp_id and
#       electionyear), plus
#   (b) wave-file rows for countries the trend file drops entirely
#       (Turkey / Norway / Switzerland / Iceland), keeping ALL shared target
#       variables — unlike the populism-project supplement in
#       Data_set/code/party_link.R, which only kept lrgen for its ESS use case.
#
# Wave-file rows before 2024 carry no electionyear; it is derived as the most
# recent CMP election year <= the wave year (what CHES vote/seat shares refer
# to), so the exact (id_manifesto, electionyear) join in mk_root_data.R can
# actually match. A wave-year proxy would match nothing (elections almost
# never fall in survey years).
#
# Naming drift between wave files and the trend file is harmonized
# (anti_islam -> anti_islam_rhetoric, people_v_elite -> people_vs_elite,
# anti_elite_salience -> antielite_salience,
# environment_salience -> enviro_salience). The old Combined_CHES_EU.rds kept
# both spellings as SEPARATE columns, which produced duplicate Stage-1 targets.
#
# Column-order contract (relied on downstream):
#   - R (mk_root_data.R 4b) averages the columns between eu_position and
#     eu_russia.
#   - Python feature scripts derive the target list positionally as the
#     columns between eu_position and eu_russia in ches_combine.csv.
#   The target block is therefore arranged with eu_position FIRST and
#   eu_russia LAST; mip_one/mip_two/mip_three/chesversion sit after the block.
#
# Outputs:
#   - source_data/ches_stack.rds   (read by mk_root_data.R)
#   - source_data/ches_combine.csv (read by the Python feature scripts)
###############################################################################

rm(list = ls())

library(pacman)
p_load(tidyverse, here, rio)

CHES_DIR <- here("source_data", "ches")
TREND_FILE <- file.path(CHES_DIR, "1999_2024_CHES_EU.csv")
WAVE_FILES <- c(
  "2010" = file.path(CHES_DIR, "2010_CHES_dataset_means.csv"),
  "2014" = file.path(CHES_DIR, "2014_CHES_dataset_means.csv"),
  "2019" = file.path(CHES_DIR, "2019_CHES_dataset_means.csv"),
  "2024" = file.path(CHES_DIR, "2024_CHES_dataset_means.csv")
)

# CHES numeric country code -> standard English country name
# (same map as Data_set/code/party_link.R)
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

# Wave-file variable names -> trend-file names (applied only when present)
wave_rename_map <- c(
  anti_islam           = "anti_islam_rhetoric",
  people_v_elite       = "people_vs_elite",
  anti_elite_salience  = "antielite_salience",
  environment_salience = "enviro_salience"
)

# Columns whose type varies across CHES files (integer vs character); coerce
# to character everywhere so bind_rows doesn't fail. None are Stage-1 targets.
TYPE_UNSTABLE <- c("mip_one", "mip_two", "mip_three", "chesversion", "family", "govt")
stabilize_types <- function(df) {
  df %>% mutate(across(any_of(TYPE_UNSTABLE), as.character))
}

# ---- (a) Trend file --------------------------------------------------------
trend <- import(TREND_FILE) %>%
  stabilize_types() %>%
  mutate(country_std = ches_country_map[as.character(country)])

unmapped <- trend %>% filter(is.na(country_std)) %>% distinct(country)
if (nrow(unmapped) > 0) {
  warning("Trend file has unmapped country code(s): ",
          paste(unmapped$country, collapse = ", "))
}

trend_countries <- unique(trend$country)

# ---- (b) Wave-file supplement for countries the trend drops ----------------
# CMP election calendar per country (for the electionyear derivation)
cmp_elections <- import(here("source_data", "MPDataset_MPDS2025a.csv")) %>%
  mutate(electionyear = year(dmy(edate))) %>%
  distinct(countryname, electionyear) %>%
  filter(!is.na(electionyear))

nearest_prior_election <- function(country_name, wave_year) {
  yrs <- cmp_elections$electionyear[cmp_elections$countryname == country_name]
  yrs <- yrs[yrs <= wave_year]
  if (length(yrs) == 0) NA_real_ else max(yrs)
}

supp_list <- list()
for (wave_year in names(WAVE_FILES)) {
  w <- import(WAVE_FILES[[wave_year]])

  # Harmonize names, keep only columns known to the trend schema
  present <- intersect(names(wave_rename_map), names(w))
  if (length(present) > 0) {
    names(w)[match(present, names(w))] <- wave_rename_map[present]
  }
  missing_codes <- setdiff(unique(w$country), trend_countries)
  if (length(missing_codes) == 0) next

  w <- w %>%
    stabilize_types() %>%
    filter(country %in% missing_codes) %>%
    dplyr::select(any_of(names(trend))) %>%
    mutate(
      year = as.numeric(wave_year),
      country_std = ches_country_map[as.character(country)]
    )

  # electionyear: use the file's own column when present (2024); otherwise
  # derive the most recent CMP election <= wave year, per country.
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
if (any(is.na(supp$electionyear))) {
  warning(sum(is.na(supp$electionyear)),
          " supplement rows have no derivable electionyear and cannot be matched.")
}

# ---- Stack and arrange columns ---------------------------------------------
ches_stack <- bind_rows(trend, supp)

meta_cols <- intersect(
  c("year", "country", "country_std", "eastwest", "eumember", "party_id",
    "party", "cmp_id", "vote", "seat", "electionyear", "epvote", "family",
    "govt"),
  names(ches_stack)
)
tail_cols <- intersect(c("mip_one", "mip_two", "mip_three", "chesversion"),
                       names(ches_stack))
target_cols <- setdiff(names(ches_stack), c(meta_cols, tail_cols))
stopifnot(all(c("eu_position", "eu_russia") %in% target_cols))
target_cols <- c("eu_position",
                 setdiff(target_cols, c("eu_position", "eu_russia")),
                 "eu_russia")

ches_stack <- ches_stack %>% dplyr::select(all_of(c(meta_cols, target_cols, tail_cols)))

# ---- Diagnostics ------------------------------------------------------------
message(sprintf(
  "ches_stack: %d rows | years %s | %d countries | %d target columns",
  nrow(ches_stack),
  paste(range(ches_stack$year, na.rm = TRUE), collapse = "-"),
  n_distinct(ches_stack$country_std),
  length(target_cols)
))
supp_summary <- ches_stack %>%
  filter(country %in% setdiff(unique(supp$country), NA)) %>%
  count(country_std, year, electionyear) %>%
  as_tibble()
print(supp_summary, n = 50)

# ---- Save --------------------------------------------------------------------
# Wave CSVs carry non-UTF-8 party names; normalize all character columns so the
# CSV write is clean and Python reads it without mojibake.
ches_stack <- ches_stack %>%
  mutate(across(where(is.character),
                ~iconv(.x, from = "", to = "UTF-8", sub = "")))

saveRDS(ches_stack, here("source_data", "ches_stack.rds"))
write.csv(ches_stack, here("source_data", "ches_combine.csv"),
          row.names = FALSE, fileEncoding = "UTF-8")
message("Saved source_data/ches_stack.rds and source_data/ches_combine.csv")
