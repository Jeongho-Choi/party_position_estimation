###############################################################################
# Title: Extract Quasi-Sentences from Manifesto Corpus
# Author: Jeongho Choi
# Latest: Feb 3, 2026
# Description:
#   Downloads manifesto corpus and saves quasi-sentences separately (not merged).
#   ONLY saves documents WITH annotations (true quasi-sentences).
#   Documents WITHOUT annotations will use fixed chunking in Python (256 tokens).
#   Output: source_data/quasi_sentences.csv
###############################################################################

#########################################
# 1. Set-up
#########################################
rm(list=ls())

library(pacman)

p_load(
  data.table,
  quanteda,
  tidyverse,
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

#########################################
# 2. Load manifesto data
#########################################
manifesto_data <- import(here("source_data", "MPDataset_MPDS2025a.csv"))
manifesto_data <- manifesto_data %>%
  mutate(id = paste0(party, "_", date),
         edate = dmy(edate),
         electionyear = year(edate))

# Pick the most recent manifesto per party-year (same as mk_root_data.R)
manifesto_data <- manifesto_data %>%
  arrange(party, edate) %>%
  group_by(party, electionyear) %>%
  arrange(desc(edate), .by_group = TRUE) %>%
  slice(1) %>%
  ungroup()

#########################################
# 3. Download quasi-sentences from API
#########################################
mp_setapikey(here("source_data", "manifesto_apikey.txt"))
cache_dir <- here("rm", "cached_manifesto_quasi")
dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)

countries <- unique(manifesto_data$countryname)
countries <- countries[!is.na(countries)]

quasi_sentence_list <- list()

for (target_country in countries) {
  cat("Processing:", target_country, "\n")

  cache_file <- file.path(cache_dir, paste0("quasi_", target_country, ".rds"))

  if (file.exists(cache_file)) {
    # Load cached quasi-sentences
    country_quasi <- readRDS(cache_file)
  } else {
    available_manifesto <- mp_availability(countryname == target_country)
    if (sum(available_manifesto$manifestos) == 0) next

    # Download corpus with metadata
    quanteda_corpus <- mp_corpus(available_manifesto) %>%
      as.data.frame(with.meta = TRUE)

    # Check if we got any data
    if (nrow(quanteda_corpus) == 0) next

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
# UTF-8 encoding for Python compatibility
quasi_sentences_filtered$text <- iconv(
  quasi_sentences_filtered$text,
  from = "",
  to = "UTF-8"
)

# Save main quasi-sentences file (only annotated documents)
write.csv(
  quasi_sentences_filtered,
  here("source_data", "quasi_sentences.csv"),
  row.names = FALSE,
  fileEncoding = "UTF-8"
)

# Save annotation summary for Python to check which manifestos have quasi-sentences
write.csv(
  annotation_summary,
  here("source_data", "quasi_sentences_summary.csv"),
  row.names = FALSE,
  fileEncoding = "UTF-8"
)

cat("\n=== Output Files ===\n")
cat("1. source_data/quasi_sentences.csv - Quasi-sentences (annotated docs only)\n")
cat("2. source_data/quasi_sentences_summary.csv - Summary per manifesto\n")
cat("\nNote: Documents without quasi-sentences will use fixed 256-token chunking in Python.\n")
cat("\nDone!\n")
