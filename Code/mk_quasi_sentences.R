###############################################################################
# Title: Extract Quasi-Sentences from Manifesto Corpus
# Author: Jeongho Choi
# Latest: Jul 12, 2026
# Description:
#   Downloads manifesto corpus and saves quasi-sentences separately (not merged).
#   ONLY saves documents WITH annotations (true quasi-sentences).
#   Documents WITHOUT annotations will use fixed chunking in Python (256 tokens).
#   Output: Data/Processed/quasi_sentences.csv
###############################################################################

#########################################
# 1. Set-up
#########################################
rm(list=ls())

# Under a C locale (e.g. nohup/cron shells) R renders non-ASCII as literal
# "<U+XXXX>" when writing CSVs — this silently corrupted every non-Latin
# quasi-sentence on 2026-07-11. Force UTF-8 or refuse to run.
if (!grepl("UTF-8", Sys.getlocale("LC_CTYPE"))) {
  Sys.setlocale("LC_ALL", "en_US.UTF-8")
  if (!grepl("UTF-8", Sys.getlocale("LC_CTYPE")))
    stop("Non-UTF-8 locale (", Sys.getlocale("LC_CTYPE"),
         ") and en_US.UTF-8 unavailable; run with LC_ALL=en_US.UTF-8.")
}

library(pacman)

p_load(
  data.table,
  quanteda,
  tidyverse,
  lubridate,
  manifestoR,
  here,
  rio
)

# Language name to ISO code mapping
language_map <- c(
  english = "en", german = "de", french = "fr", dutch = "nl",
  spanish = "es", portuguese = "pt", italian = "it", swedish = "sv",
  finnish = "fi", greek = "el", danish = "da", hungarian = "hu",
  polish = "pl", slovak = "sk", slovenian = "sl", czech = "cs",
  estonian = "et", latvian = "lv", lithuanian = "lt", bulgarian = "bg",
  romanian = "ro", croatian = "hr", turkish = "tr", norwegian = "no",
  irish = "ga", maltese = "mt", luxembourgish = "lb", icelandic = "is",
  galician = "gl", catalan = "ca", japanese = "ja", hebrew = "he",
  albanian = "sq", armenian = "hy", bosnian = "bs", `serbian-latin` = "sr", `serbian-cyrillic` = "sr",
  georgian = "ka", macedonian = "mk", russian = "ru", ukrainian = "uk", korean = "ko"
)

normalize_language <- function(lang) {
  lang_clean <- tolower(trimws(as.character(lang)))
  ifelse(lang_clean %in% names(language_map), language_map[lang_clean], lang_clean)
}

# UTF-8 conversion with a loss report (same helper as mk_root_data.R): plain
# iconv() turns a string with any unconvertible byte into NA — the whole
# quasi-sentence would vanish silently. Count would-be losses, warn, and
# strip only the bad bytes.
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

#########################################
# 2. Load manifesto data
#########################################
manifesto_data <- import(here("Data", "Raw", "MPDataset_MPDS2025a.csv"))
manifesto_data <- manifesto_data %>%
  rename(edate_raw = edate) %>%
  mutate(id = paste0(party, "_", date),
         edate = lubridate::dmy(edate_raw),
         electionyear = lubridate::year(edate))

# Same guards as mk_root_data.R: an unparsed date -> NA electionyear would
# make the dedup below collapse a party's bad-date manifestos into one
# NA-year group, silently diverging this corpus from the root data.
bad_dates <- manifesto_data %>% filter(!is.na(edate_raw), is.na(edate))
if (nrow(bad_dates) > 0) {
  print(bad_dates %>% dplyr::select(party, date, edate_raw))
  stop("Some CMP election dates could not be parsed.")
}
bad_keys <- manifesto_data %>% filter(is.na(party) | is.na(date) | is.na(electionyear))
if (nrow(bad_keys) > 0) {
  stop(nrow(bad_keys), " manifesto rows have missing party, date, or electionyear.")
}

# Pick the most recent manifesto per party-year (same as mk_root_data.R;
# double-election earlier versions add no training data — decision 2026-07-11)
manifesto_data <- manifesto_data %>%
  arrange(party, edate) %>%
  group_by(party, electionyear) %>%
  arrange(desc(edate), .by_group = TRUE) %>%
  slice(1) %>%
  ungroup()

#########################################
# 3. Download quasi-sentences from API
#########################################
mp_setapikey(here("Data", "Raw", "manifesto_apikey.txt"))
# Set TRUE to re-download all quasi corpora from the API (same flag semantics
# as mk_root_data.R; previously a refresh required deleting the cache dir).
force_refresh <- FALSE
# Cache keyed to the CMP dataset version (same policy as mk_root_data.R);
# must match the MPDataset CSV read above.
CMP_VERSION <- "MPDS2025a"
# Pin the text corpus to the version matching MPDS2025a (corpus "2025-1":
# the newest originals in the cache were added in 2025-1, none later). Without this, mp_corpus() returns
# the LATEST corpus, so any cache refill would store newer texts under the
# MPDS2025a label (pipeline review 2026-12-30).
CMP_CORPUS_VERSION <- "2025-1"
mp_use_corpus_version(CMP_CORPUS_VERSION)
cache_dir <- here("Data", "Processed", "rm", "cached_manifesto_quasi", CMP_VERSION)
dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)

countries <- unique(manifesto_data$countryname)
countries <- countries[!is.na(countries)]

quasi_sentence_list <- list()

for (target_country in countries) {
  cat("Processing:", target_country, "\n")

  cache_file <- file.path(cache_dir, paste0("quasi_", target_country, ".rds"))

  if (!force_refresh && file.exists(cache_file)) {
    # Load cached quasi-sentences
    country_quasi <- readRDS(cache_file)
  } else {
    available_manifesto <- mp_availability(countryname == target_country)
    if (sum(available_manifesto$manifestos, na.rm = TRUE) == 0) next

    # Download corpus with metadata
    quanteda_corpus <- mp_corpus(available_manifesto) %>%
      as.data.frame(with.meta = TRUE)

    # Check if we got any data
    if (nrow(quanteda_corpus) == 0) next

    # Docs with annotations = NA match neither TRUE nor FALSE: they are
    # correctly excluded here (no quasi-sentences -> fixed-chunking fallback
    # via the summary file), but say so instead of staying silent
    # (parity with mk_root_data.R).
    n_na_annot <- sum(is.na(as.logical(quanteda_corpus$annotations)))
    if (n_na_annot > 0) {
      warning(sprintf("%s: %d rows have missing annotation status; treated as unannotated.",
                      target_country, n_na_annot))
    }

    # ONLY keep annotated documents (true quasi-sentences)
    # Unannotated documents will use fixed chunking in Python
    country_quasi <- quanteda_corpus %>%
      filter(annotations == TRUE) %>%
      dplyr::select(
        manifesto_id,
        text,
        cmp_code,       # CMP code for this quasi-sentence
        pos,            # position within document
        language
      ) %>%
      mutate(text = as.character(text))

    # Save cache
    saveRDS(country_quasi, cache_file)
  }

  if (nrow(country_quasi) > 0) {
    quasi_sentence_list[[length(quasi_sentence_list) + 1]] <- country_quasi
  }
}

#########################################
# 4. Combine and process
#########################################
quasi_sentences_all <- bind_rows(quasi_sentence_list)

# Add language normalization
quasi_sentences_all <- quasi_sentences_all %>%
  mutate(language_norm = normalize_language(language))

# Filter to only manifestos in our main dataset
valid_manifesto_ids <- unique(manifesto_data$id)
quasi_sentences_filtered <- quasi_sentences_all %>%
  filter(manifesto_id %in% valid_manifesto_ids)

# Create summary: which manifestos have quasi-sentences
annotation_summary <- quasi_sentences_filtered %>%
  group_by(manifesto_id) %>%
  summarise(
    has_quasi_sentences = TRUE,
    num_quasi_sentences = n(),
    .groups = "drop"
  )

# Add manifestos without quasi-sentences to summary
all_manifesto_ids <- data.frame(manifesto_id = valid_manifesto_ids)
annotation_summary <- all_manifesto_ids %>%
  left_join(annotation_summary, by = "manifesto_id") %>%
  mutate(
    has_quasi_sentences = ifelse(is.na(has_quasi_sentences), FALSE, has_quasi_sentences),
    num_quasi_sentences = ifelse(is.na(num_quasi_sentences), 0, num_quasi_sentences)
  )

cat("\n=== Annotation Summary ===\n")
cat("Total manifestos:", nrow(annotation_summary), "\n")
cat("With quasi-sentences:", sum(annotation_summary$has_quasi_sentences), "\n")
cat("Without quasi-sentences (will use fixed chunking):", sum(!annotation_summary$has_quasi_sentences), "\n")
cat("Total quasi-sentences:", nrow(quasi_sentences_filtered), "\n")

#########################################
# 5. Save output
#########################################
# UTF-8 encoding for Python compatibility (iconv_utf8: plain iconv would
# NA out any quasi-sentence containing one unconvertible byte)
quasi_sentences_filtered$text <- iconv_utf8(
  quasi_sentences_filtered$text, "quasi_sentences"
)

# Deterministic row order: document, then position within document
# (consumers currently pool chunks order-invariantly, but rely on nothing).
quasi_sentences_filtered <- quasi_sentences_filtered %>%
  arrange(manifesto_id, pos)

# Save main quasi-sentences file (only annotated documents)
write.csv(
  quasi_sentences_filtered,
  here("Data", "Processed", "quasi_sentences.csv"),
  row.names = FALSE,
  fileEncoding = "UTF-8"
)

# Save annotation summary for Python to check which manifestos have quasi-sentences
write.csv(
  annotation_summary,
  here("Data", "Processed", "quasi_sentences_summary.csv"),
  row.names = FALSE,
  fileEncoding = "UTF-8"
)

cat("\n=== Output Files ===\n")
cat("1. Data/Processed/quasi_sentences.csv - Quasi-sentences (annotated docs only)\n")
cat("2. Data/Processed/quasi_sentences_summary.csv - Summary per manifesto\n")
cat("\nNote: Documents without quasi-sentences will use fixed 256-token chunking in Python.\n")
cat("\nDone!\n")
