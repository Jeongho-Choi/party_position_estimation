###############################################################################
# Title: Create FastText Embedding for Train and Test Data 
# Author: Jeongho Choi
# Latest: Jan 20, 2026
################################################################################

#########################################
# 1. Set-up
#########################################
  rm(list=ls())
  
  library(conText)
  library(quanteda)
  library(dplyr)
  library(data.table)
  library(readr)
  library(ggplot2)
  library(here)

  root_data_all_list <- readRDS(here("rm", "root_datasets.rds"))
  
  # Create a vector of target_ches
  ches_combine <- readRDS(here("source_data", "Combined_CHES_EU.rds"))
  
  target_ches <- names(ches_combine)[
    which(names(ches_combine) == "eu_position"):
      which(names(ches_combine) == "eu_russia")
  ]
  
  target_ches <- setdiff(target_ches, c("mip_one", "mip_two", "mip_three", "chesversion", "seatperc"))
  rm(ches_combine)
  
  is_valid_data <- function(x) {
    is.matrix(x) && !is.na(nrow(x)) && nrow(x) > 0
  }

#########################################
# 2. Pre-Trained Fasttext embedding (Original)
# https://alcembeddings.org/index.html
#########################################
  
#########################################
# 3. Pre-Trained Fasttext embedding (Wirsching et al 2025)
# https://alcembeddings.org/index.html
#########################################
  

  output_dir <- here("rm", "embedding", "fasttext")
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

  prob_train_all_list <- list()
  
  apply_frequency <- TRUE
  count_threshold <- 5

  for (dataset_name in names(root_data_all_list)) {
    dataset1 <- root_data_all_list[[dataset_name]] %>%
      ungroup() %>% 
      filter(!is.na(text)) # Drop rows without text
    
    countries <- unique(dataset1$country_std)
    prob_train_list <- list()
    
    unique(dataset1$language)
    unique(dataset1$language_norm)
    
    # Matched with https://alcembeddings.org/alcdata

    
    dataset1$language_norm <- dataset1$language
    
    for (target_country in countries) {
      data_country <- dataset1 %>% filter(country_std == target_country)
      languages <- unique(data_country$language)
      
      for (lang in languages) {
        data_subset <- data_country %>% filter(language == lang)
        language_two <- unique(data_subset$language_norm)
        if (length(language_two) == 0) language_two <- NA
        
        corpus_lang <- quanteda::corpus(
          data_subset,
          text_field = "text",
          docid_field = "manifesto_id"
        )
        
        for (opt in preprocess_options) {
          tokens_clean <- tokens(corpus_lang, what = "word")
          
          # Remove stopwords
          if (opt$stop) {
            stopword_list <- tryCatch(
              stopwords::stopwords(lang, source = "stopwords-iso"),
              error = function(e) NULL
            )
            
            if (!is.null(stopword_list)) {
              tokens_clean <- tokens_select(tokens_clean, pattern = stopword_list, selection = "remove")
            } else if (!is.na(language_two)) {
              stopword_list2 <- tryCatch(
                stopwords::stopwords(language_two, source = "stopwords-iso"),
                error = function(e) NULL
              )
              if (!is.null(stopword_list2)) {
                tokens_clean <- tokens_select(tokens_clean, pattern = stopword_list2, selection = "remove")
              } else {
                message("No stopword list for: ", lang, " / ", language_two)
              }
            }
          }
          
          # Stemming
          if (opt$stem) {
            tokens_clean <- tryCatch(
              tokens_wordstem(tokens_clean, language = lang),
              error = function(e) {
                if (!is.na(language_two)) {
                  tryCatch(
                    tokens_wordstem(tokens_clean, language = language_two),
                    error = function(e2) tokens_clean
                  )
                } else {
                  tokens_clean
                }
              }
            )
          }
          
          dfm_clean <- dfm(tokens_clean, tolower = TRUE, verbose = FALSE)
          
          # Frequency trim
          if (apply_frequency) {
            dfm_clean <- dfm_trim(
              dfm_clean,
              termfreq_type = "count",
              min_termfreq = count_threshold
            )
          }
          
          dfm_tfidf <- dfm_tfidf(dfm_clean)
          
          dtm_count <- as.matrix(dfm_clean)
          dtm_tfidf <- as.matrix(dfm_tfidf)
          dtm_id <- rownames(dtm_count)
          
          for (target_ches_i in target_ches) {
            final_data <- data_subset %>%
              rename(ches_target = !!sym(target_ches_i), target_doc_id = manifesto_id) %>%
              filter(target_doc_id %in% dtm_id)
            
            if (nrow(final_data) == 0) next
            if (sum(is.na(final_data$ches_target)) == nrow(final_data)) next
            
            target_value <- final_data %>%
              dplyr::select(target_doc_id, ches_target) %>%
              arrange(match(target_doc_id, dtm_id))
            
            dtm_count_aligned <- dtm_count[target_value$target_doc_id, , drop = FALSE]
            dtm_tfidf_aligned <- dtm_tfidf[target_value$target_doc_id, , drop = FALSE]
            
            your_dtm <- cbind(target_value$ches_target, dtm_count_aligned)
            colnames(your_dtm)[1] <- "ches_target"
            
            train_data <- your_dtm[complete.cases(your_dtm), ]
            if (is.null(nrow(train_data))) train_data <- as.matrix(t(train_data))
            
            test_data <- your_dtm[!complete.cases(your_dtm), ]
            if (is.null(nrow(test_data))) test_data <- as.matrix(t(test_data))
            
            dataset_dir <- file.path(output_dir, dataset_name, target_country)
            dir.create(dataset_dir, recursive = TRUE, showWarnings = FALSE)
            
            if (is_valid_data(train_data) && is_valid_data(test_data)) {
              test_data <- rbind(train_data, test_data)
              test_data <- test_data[!complete.cases(test_data), ]
              
              saveRDS(train_data, file.path(dataset_dir,
                                            paste0("train_data_", target_ches_i, "_", lang, "_", opt$tag, ".rds")))
              saveRDS(test_data, file.path(dataset_dir,
                                           paste0("test_data_", target_ches_i, "_", lang, "_", opt$tag, ".rds")))
            }
            
            your_dtm_tfidf <- cbind(target_value$ches_target, dtm_tfidf_aligned)
            colnames(your_dtm_tfidf)[1] <- "ches_target"
            
            train_data_tfidf <- your_dtm_tfidf[complete.cases(your_dtm_tfidf), ]
            if (is.null(nrow(train_data_tfidf))) train_data_tfidf <- as.matrix(t(train_data_tfidf))
            
            test_data_tfidf <- your_dtm_tfidf[!complete.cases(your_dtm_tfidf), ]
            if (is.null(nrow(test_data_tfidf))) test_data_tfidf <- as.matrix(t(test_data_tfidf))
            
            if (is_valid_data(train_data_tfidf) && is_valid_data(test_data_tfidf)) {
              test_data_tfidf <- rbind(train_data_tfidf, test_data_tfidf)
              test_data_tfidf <- test_data_tfidf[!complete.cases(test_data_tfidf), ]
              
              saveRDS(train_data_tfidf, file.path(dataset_dir,
                                                  paste0("train_data_", target_ches_i, "_", lang, "_", opt$tag, "_tfidf.rds")))
              saveRDS(test_data_tfidf, file.path(dataset_dir,
                                                 paste0("test_data_", target_ches_i, "_", lang, "_", opt$tag, "_tfidf.rds")))
            }
            
            saved_count <- is_valid_data(train_data) && is_valid_data(test_data)
            train_number <- if (saved_count) nrow(train_data) else 0
            test_number <- if (saved_count) nrow(test_data) else 0
            prob_value <- if (saved_count) train_number / (train_number + test_number) else NA_real_
            
            prob_train_list[[length(prob_train_list) + 1]] <- data.frame(
              dataset = dataset_name,
              country = target_country,
              language = lang,
              target_ches = target_ches_i,
              train_number = train_number,
              test_number = test_number,
              prob_value = prob_value,
              stemmed = opt$stem,
              stopwords_removed = opt$stop
            )
          }
        }
      }
    }
  
  prob_train_all_list[[dataset_name]] <- bind_rows(prob_train_list)
}

prob_train_all <- bind_rows(prob_train_all_list)
write.csv(prob_train_all, 
          file.path(output_dir, "train_test_coverage.csv"),
          row.names = FALSE)