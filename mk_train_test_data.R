###############################################################################
# Title: Creat Train & Test Data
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

#########################################
# 2. Calling the data set
#########################################
# Load CHES and CMP/MPDS datasets, then create a manifesto-level ID.

  # CHES
    ches_combine <- readRDS(here("source_data", "Combined_CHES_EU.rds")) 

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
    
      
  #Check if the country names are well matched between CHES and Manifesto
    ches_country<-unique(ches_combine$country_std)
    mani_country<-unique(manifesto_data$countryname)
    length(ches_country[ches_country %in% mani_country]) #Perfectly Matched!
    
#########################################
# 3. Combine CHES and Manifesto
#########################################
# Use the master party link to align CHES party IDs with manifesto IDs.
# Resolve one-to-one matches automatically and handle ambiguous cases manually.
# Create two variants: (1) closest-in-time CHES evaluations and (2) averaged CHES evaluations.
    
    link <- readRDS(here("source_data", "master_party_link.rds"))
    
    #Main is CHES as this is the training data
    link <- link %>% 
      dplyr::select(id_ches, id_manifesto, id_parlgov, partyfacts_id, -country)
    
    #Reorder the dataset based on CHES id  
    link_ches <- link %>% filter(!is.na(id_ches)) %>% 
      tidyr::separate_rows(id_ches, sep = "\\|") %>% mutate(id_ches = as.numeric(id_ches)) %>% 
      group_by(id_ches) %>% 
      summarise(id_manifesto = paste(unique(id_manifesto), collapse = "|"),
                id_parlgov = paste(unique(id_parlgov), collapse = "|"),
                partyfacts_id = paste(unique(partyfacts_id), collapse = "|")) %>% 
      ungroup() %>% 
      mutate(id_manifesto  = ifelse(id_manifesto=="NA", NA, id_manifesto),
             id_parlgov    = ifelse(id_parlgov=="NA", NA,   id_parlgov),
             partyfacts_id = ifelse(partyfacts_id=="NA", NA, partyfacts_id)) %>% 
      distinct()
    
    ches2 <- ches_combine %>%
      left_join(link_ches, by = c("party_id" = "id_ches")) %>%
      rename(id_ches = party_id) %>% 
      dplyr::select(country_std, colnames(link_ches), everything())
    
    ches2 <- ches2 %>% mutate(id_manifesto = case_when(
      is.na(id_manifesto) ~ as.character(cmp_id),
      TRUE ~ id_manifesto
    ))
    
    #Match ches2 and manifesto data
      # One CHES party id can be matched to multiple manifesto id    
      #Split ches2 by matched manifesto_id

      ches2 <- ches2 %>% filter(!is.na(id_manifesto)) %>%
        tidyr::separate_rows(id_manifesto, sep = "\\|") %>% mutate(id_manifesto = as.numeric(id_manifesto))
      
      # One CHES party id can be matched to one unique manifesto id (No problem)
      # Multiple ches parties can matched to one unique manifesto id (need to be handled)
      # One manifesto id should be linked to one ches evaluation
      
      check <- ches2 %>% dplyr::select(colnames(link)) %>% 
        group_by(id_manifesto) %>% 
        summarise(id_ches = paste(unique(id_ches), collapse = "|"), .groups = "drop")
      
      check <- check %>% 
        group_by(id_ches) %>% 
        summarise(id_manifesto = paste(unique(id_manifesto), collapse = "|"), .groups = "drop")

      check2 <- check %>% mutate(multiple  = grepl(pattern = "\\|", id_ches),
                                 multiple2 = grepl(pattern = "\\|", id_manifesto)) %>% 
        filter(multiple==FALSE, multiple2==FALSE) %>% dplyr::select(-multiple, -multiple2)
      
      #IDs in check2 are clean that are connected one-to-one
      sum(duplicated(check2$id_ches))
      sum(duplicated(check2$id_manifesto))
      
      ches2_one   <- ches2 %>% filter(id_manifesto %in% check2$id_manifesto, id_ches %in% check2$id_ches)
      ches2_mixed <- anti_join(ches2, ches2_one, by = c("id_manifesto", "id_ches"))
      
      #Among one-to-one matched cases, there is a need to handle the case where multiple ches evaluations exist in one election year.
        ches2_one <- ches2_one %>% group_by(id_ches, electionyear) %>% mutate(check = n())
        
        ches2_one_multi <- ches2_one %>% filter(check>1)
        ches2_one       <- ches2_one %>% filter(check==1)
        
        #1) Prioritize the evaluation that was made close to the manifesto
        #2) average the evaluation
        
        #First approach
        ches2_one_multi1 <- ches2_one_multi %>%
          arrange(id_ches, electionyear) %>%
          group_by(id_ches, electionyear) %>% 
          arrange(year) %>% 
          slice(1) %>%  # pick the earliest year for each group
          ungroup()
        
        #Second approach
        # Identify the variable range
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
        
        ches2_one1 <- bind_rows(ches2_one, ches2_one_multi1)
        ches2_one2 <- bind_rows(ches2_one, ches2_one_multi2)
      
      #Address ches that are linked to multiple manifesto id since they follow different party identification rule
      check <- ches2_mixed %>% group_by(id_manifesto, id_ches) %>% summarise(freq = n(), .groups = "drop") %>% distinct()
      unique(check$id_ches)
      #Manually check which a pair of cmp and ches id correct
      # https://visuals.manifesto-project.wzb.eu/mpdb-shiny/cmp_dashboard_dataset/#
      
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
      
      #Second one cmp with multiple ches
        check <- ches2_mixed2 %>% group_by(id_manifesto, electionyear) %>% 
          summarise(id_ches = paste0(unique(id_ches), collapse = "|"), .groups = "drop") %>% distinct()
        
        drop_rows <- check %>%
          filter(grepl("\\|", id_ches))
        
        drop_rows <- drop_rows %>%
          separate_rows(id_ches, sep = "\\|") %>% 
          mutate(id_ches = case_when(
            id_manifesto == 31421 ~ "622",
            id_manifesto == 32230 ~ "850",
            TRUE ~ id_ches
          )) %>% mutate(id_ches = as.numeric(id_ches)) %>% distinct()
        
        ches2_mixed3 <- ches2_mixed2 %>%
          anti_join(drop_rows, by = c("id_manifesto", "electionyear", "id_ches"))
      
      #Finally, combine them
        ches2_final1 <- bind_rows(ches2_one1, ches2_mixed3)
        ches2_final2 <- bind_rows(ches2_one2, ches2_mixed3)
    
    #Last check one-to-one
    #One close to election
    match_close <- ches2_final1 %>% 
      left_join(manifesto_data %>% dplyr::select(id_manifesto = party,
                                                 date,
                                                 electionyear,
                                                 id),
                by = c("id_manifesto", "electionyear")) %>% dplyr::select(-check)
    #Average
    match_avg <- ches2_final2 %>% 
      left_join(manifesto_data %>% dplyr::select(id_manifesto = party,
                                                 date,
                                                 electionyear,
                                                 id),
                by = c("id_manifesto", "electionyear")) %>% dplyr::select(-check)
       
#########################################
# 4. Create Train & Test data
#########################################
# Define CHES targets and build train/test sets by country and language.
# For each country: download manifesto texts, group by manifesto ID, and build DTM features.
# For each target and language: rows with CHES targets become training data; missing targets become test data.
# Save outputs and a summary CSV of train/test counts by country, target, and language.
  #Create a vector of target_ches
  target_ches <- names(ches_combine)[
    which(names(ches_combine) == "eu_position"):
      which(names(ches_combine) == "eu_russia")
  ]
  target_ches <- setdiff(target_ches, c("mip_one", "mip_two", "mip_three", "chesversion", "seatperc"))
  
  #Party manifesto corpus
  mp_setapikey(here("source_data", "manifesto_apikey.txt"))
  cache_dir <- here("rm", "cache_manifesto")     # where we store cached corpora by country
  dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE) # create cache dir once if missing
  
  ches_country <- unique(match_close$country_std)  
  ches_country <- setdiff(ches_country, c("Malta")) #Malta has no manifesto
  
  #Sum functions that are necessary to run the code below
    is_valid_data <- function(x) {
      is.matrix(x) && !is.na(nrow(x)) && nrow(x) > 0
    }
    
    # Language name to ISO code mapping
    language_map <- list(
      "english" = "en", "german" = "de", "french" = "fr", "dutch" = "nl",
      "spanish" = "es", "portuguese" = "pt", "italian" = "it", "swedish" = "sv",
      "finnish" = "fi", "greek" = "el", "danish" = "da", "hungarian" = "hu",
      "polish" = "pl", "slovak" = "sk", "slovenian" = "sl", "czech" = "cs",
      "estonian" = "et", "latvian" = "lv", "lithuanian" = "lt", "bulgarian" = "bg",
      "romanian" = "ro", "croatian" = "hr", "turkish" = "tr", "norwegian" = "no",
      "irish" = "ga", "maltese" = "mt", "luxembourgish" = "lb", "icelandic" = "is"
    )
    supported_langs <- stopwords::stopwords_getlanguages("stopwords-iso")
  
  #Creat train and test data for each configulation
  diff_data <-c("match_close", "match_avg")
  
  prob_train_all_list <- list() # collect per-dataset summaries for a single overall summary

  for (dataset_name in diff_data){
    dataset1 <- get(dataset_name)
    
    #Set the summary of match rate
    prob_train_list <- list() # collect rows in a list for faster binding at the end
  
    #Clean the manifesto corpus
    for (i in ches_country) {
      cat(dataset_name, "Working on:", i, "\n")
      target_country <- i
      dir.create(here("rm", dataset_name, target_country, "Test_Train"), recursive = TRUE, showWarnings = FALSE)
      
      cache_file <- file.path(cache_dir, paste0("combined_", target_country, ".rds")) # cache path per country
      if (file.exists(cache_file)) { # reuse cached corpus to avoid repeated API calls
        combined <- readRDS(cache_file) # load cached combined corpus
      } else {
        available_manifesto <- mp_availability(countryname == target_country) # list available manifestos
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
      
      manifesto_meta <- docvars(combined) %>%
        left_join(dataset1 %>% dplyr::select(-date, -party), by = "id", relationship = "one-to-one")
      
      languages <- unique(manifesto_meta$language)
      doc_term_matrices <- list()
      
      #Preprocessing
      #Various languages and some langs are not supported by stopwords
      for (lang in languages) {
        
        # 1st - use the value as it is
        can_use_stopwords <- TRUE
        stopword_list <- tryCatch({
          stopwords::stopwords(lang, source = "stopwords-iso")
        }, error = function(e) {
          can_use_stopwords <<- FALSE
          NULL
        })
        
        # 2nd - map the language to the one supported by the stopwords
        if (!can_use_stopwords) {
          lang_code <- language_map[[tolower(lang)]]
          if (!is.null(lang_code)) {
            stopword_list <- tryCatch({
              stopwords::stopwords(lang_code, source = "stopwords-iso")
            }, error = function(e) {
              can_use_stopwords <<- FALSE
              NULL
            })
            
            if (!is.null(stopword_list)) {
              can_use_stopwords <- TRUE
            }
          }
        }
        
          if (can_use_stopwords && !is.null(stopword_list)) {
            # Tokenize and clean text for this language, then remove stopwords.
            tokens_clean <- combined %>%
              corpus_subset(language == lang) %>%
              tokens(what = "word", remove_punct = TRUE, remove_symbols = TRUE,
                     remove_numbers = TRUE, remove_url = TRUE, remove_separators = TRUE) %>%
              tokens_select(pattern = stopword_list, selection = "remove")
            
            # Build DFM with counts, then convert to TF-IDF weights.
            dfm_clean <- dfm(tokens_clean, tolower = TRUE, verbose = FALSE) %>%
              dfm_wordstem()
            
            dfm_tfidf <- dfm_tfidf(dfm_clean) # TF-IDF weights for an alternative representation
            
            # Store both count and TF-IDF versions for reuse in later loops.
            doc_term_matrices[[lang]] <- list(
              count = dfm_clean, # raw counts
              tfidf = dfm_tfidf  # TF-IDF weights
            )
        } else {
          print(paste0("Skipping language due to unsupported stopwords: ", lang))
        }
      }
      #Icelandic language would be skipped due to the absence of stopword list
      #NA appear one time as the language for one party manifesto in Italy appear NA

      #Create a train and test data
      for (target_ches_i in target_ches) {
        final_data <- manifesto_meta %>%
          rename(ches_target = !!sym(target_ches_i), target_doc_id = id)
        
        for (lang in names(doc_term_matrices)) {
          # Limit to the current language; skip if no documents.
          data_subset <- final_data %>% filter(language == lang)
          if (nrow(data_subset) == 0) next
          
          # Pull count/TF-IDF matrices for the current language.
          dtm_bundle <- doc_term_matrices[[lang]]
          dtm_count <- as.matrix(dtm_bundle$count)
          dtm_tfidf <- as.matrix(dtm_bundle$tfidf)
          dtm_id <- rownames(dtm_count) #For arrange later
          
          # Keep only manifesto IDs that exist in the DTM rows.
          data_subset <- data_subset %>% filter(target_doc_id %in% dtm_id)
          if (nrow(data_subset) == 0) next
          
          # Align targets to DTM row order for safe binding.
          target_value <- data_subset %>%
            dplyr::select(target_doc_id, ches_target) %>%
            arrange(match(target_doc_id, dtm_id))
          
          # Subset DTM rows to the aligned manifesto order.
          dtm_count <- dtm_count[target_value$target_doc_id, , drop = FALSE]
          dtm_tfidf <- dtm_tfidf[target_value$target_doc_id, , drop = FALSE]
          
          #combine dtm and ches_evaluation (count)
          your_dtm <- cbind(target_value$ches_target, dtm_count)
          colnames(your_dtm)[1] <- "ches_target"
          
          # Split into train/test based on whether ches_target is missing.
          train_data <- your_dtm[complete.cases(your_dtm), ]
          #if train_data has only 1 observation, it is no longer matrix.
          if (is.null(nrow(train_data))){
            train_data <-as.matrix(t(train_data))
          }
          
          test_data  <- your_dtm[!complete.cases(your_dtm), ]
          #if test_data has only 1 observation, it is no longer matrix.
          if (is.null(nrow(test_data))){
            test_data <-as.matrix(t(test_data))
          }
          
          # Save count-based train/test matrices.
          if (is_valid_data(train_data) && is_valid_data(test_data)) {
            test_data <- rbind(train_data, test_data)
            test_data <- test_data[!complete.cases(test_data), ]
            
            saveRDS(train_data, here("rm", dataset_name, target_country, "Test_Train",
                                     paste0(target_country, "_train_data_", target_ches_i, "_", lang, ".rds")))
            saveRDS(test_data, here("rm", dataset_name, target_country, "Test_Train",
                                    paste0(target_country, "_test_data_", target_ches_i, "_", lang, ".rds")))
          }

          # TF-IDF version (same splits, different feature weights)
          your_dtm_tfidf <- cbind(target_value$ches_target, dtm_tfidf)
          colnames(your_dtm_tfidf)[1] <- "ches_target"
          
          # Split TF-IDF matrices into train/test using the same missingness rule.
          train_data_tfidf <- your_dtm_tfidf[complete.cases(your_dtm_tfidf), ]
          if (is.null(nrow(train_data_tfidf))){
            train_data_tfidf <- as.matrix(t(train_data_tfidf))
          }
          
          test_data_tfidf <- your_dtm_tfidf[!complete.cases(your_dtm_tfidf), ]
          if (is.null(nrow(test_data_tfidf))){
            test_data_tfidf <- as.matrix(t(test_data_tfidf))
          }
          
          # Save TF-IDF train/test matrices.
          if (is_valid_data(train_data_tfidf) && is_valid_data(test_data_tfidf)) {
            test_data_tfidf <- rbind(train_data_tfidf, test_data_tfidf)
            test_data_tfidf <- test_data_tfidf[!complete.cases(test_data_tfidf), ]
            
            saveRDS(train_data_tfidf, here("rm", dataset_name, target_country, "Test_Train",
                                           paste0(target_country, "_train_data_", target_ches_i, "_", lang, "_tfidf.rds")))
            saveRDS(test_data_tfidf, here("rm", dataset_name, target_country, "Test_Train",
                                          paste0(target_country, "_test_data_", target_ches_i, "_", lang, "_tfidf.rds")))
          }
          
          # Record coverage based on successfully saved count data.
          saved_count <- is_valid_data(train_data) && is_valid_data(test_data)
          train_number <- if (saved_count) nrow(train_data) else 0
          test_number <- if (saved_count) nrow(test_data) else 0
          prob_value <- if (saved_count) train_number / (train_number + test_number) else NA_real_
          
          prob_train_list[[length(prob_train_list) + 1]] <- data.frame( # store one summary row
            country = i, # country identifier
            language = lang, # language identifier
            target_ches = target_ches_i, # CHES target variable
            train_number = train_number, # count of training rows saved
            test_number  = test_number, # count of test rows saved
            prob_value = prob_value, # train share from saved data
            dataset = dataset_name
          )
        }
      }
    }
    prob_train <- bind_rows(prob_train_list) # bind list into a data.frame once
    prob_train_all_list[[dataset_name]] <- prob_train # store per-dataset summary
  }
  
  # Overall summary by language and issue (target_ches), across datasets
  prob_train_all <- bind_rows(prob_train_all_list) # combine all datasets once
  write.csv(prob_train_all,
            here("rm", "train_test_coverage.csv"), # overall summary output
            row.names = FALSE)
  
  #The final output have 0 for both training and test datasets for pairs. In those cases, traning and test data are not created for that
  #Thus, they should be excluded when calculating the mean number of datasets since they are not used for model training
