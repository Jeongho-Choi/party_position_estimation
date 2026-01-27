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
# 3. Findings all manifesto corpus to train local model
#########################################
  force_refresh <- FALSE #If want to update, please set it as True (#Last update: Jan 20, 2026)
  
  #Party_manifesto
  manifesto_data2<-import(here("source_data", "MPDataset_MPDS2025a.csv")) 
  manifesto_data2<-manifesto_data2 %>% mutate(id = paste0(party, "_", date))
  manifesto_data2<-manifesto_data2 %>% mutate(edate=dmy(edate),
                                            electionyear = year(edate))
  
  #Some parties have multiple manifesto within one year due to the occurrence of multiple elections one year
  #Pick the one that is more recent
  manifesto_data2 <- manifesto_data2 %>%
    arrange(party, edate) %>%
    group_by(party, electionyear) %>% 
    arrange(desc(edate), .by_group = TRUE) %>%
    ungroup()
  
  mp_setapikey(here("source_data", "manifesto_apikey.txt"))
  cache_dir <- here("rm", "cached_manifesto")     # where we store cached corpora by country
  dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE) # create cache dir once if missing
  
  countries <- unique(manifesto_data2$countryname)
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
  
  manifesto_with_text2 <- manifesto_data2 %>%
    left_join(text_meta_all, by = c("id" = "manifesto_id"))
  
  manifesto_with_text2 <- manifesto_with_text2 %>% 
    mutate(text_bi = if_else(!is.na(text) & nzchar(text), 1L, 0L))
  
  manifesto_with_text2 <- manifesto_with_text2 %>% mutate(language_norm = normalize_language(language))
  
  #For compatibility with python
  if ("text" %in% names(manifesto_with_text2)) {
    manifesto_with_text2$text <- iconv(manifesto_with_text2$text, from = "", to = "UTF-8")
  }
  
  write.csv(manifesto_with_text2,
            here("source_data", "manifesto_with_text2.csv"),
            row.names = FALSE,
            fileEncoding = "UTF-8")
  
  rm(list = setdiff(ls(), "manifesto_with_text"))
  
#########################################
# 3. Combine CHES and Manifesto
#########################################
  # Use the master party link to align CHES party IDs with manifesto IDs.
  # Resolve one-to-one matches automatically and handle ambiguous cases manually.
  # Create two variants: (1) closest-in-time CHES evaluations and (2) averaged CHES evaluations.
  
  # CHES
  ches_combine <- readRDS(here("source_data", "Combined_CHES_EU.rds")) 
  
  link <- readRDS(here("source_data", "master_party_link.rds"))
  
  #Check if the country names are well matched between CHES and Manifesto
  ches_country<-unique(ches_combine$country_std)
  mani_country<-unique(manifesto_with_text$countryname)
  length(ches_country[ches_country %in% mani_country]) #Perfectly Matched!
  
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
    tidyr::separate_rows(id_ches, sep = "\\|") %>% 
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
  #Base should be a manifesto dataset
  manifesto_base <- manifesto_with_text %>%
    dplyr::select(
      id_manifesto = party, date, electionyear,
      manifesto_id = id, language, language_norm, text
    )

  match_close <- manifesto_base %>% 
    left_join(ches2_final1, by = c("id_manifesto", "electionyear")) %>% 
    dplyr::select(-any_of("check"))
  match_avg <- manifesto_base %>% 
    left_join(ches2_final2, by = c("id_manifesto", "electionyear")) %>% 
    dplyr::select(-any_of("check"))
  
  if ("text" %in% names(match_close)) {
    match_close$text <- iconv(match_close$text, from = "", to = "UTF-8")
  }
  if ("text" %in% names(match_avg)) {
    match_avg$text <- iconv(match_avg$text, from = "", to = "UTF-8")
  }

#########################################
# 4. Create Root Data
#########################################
  # Save as a single list with match_close and match_avg.
  root_data_all_list <- list(
    match_close = match_close,
    match_avg = match_avg
  )
  saveRDS(root_data_all_list, here("source_data", "root_datasets.rds"))
  
  #For python
  write.csv(match_close,
            here("source_data", "match_close.csv"),
            row.names = FALSE,
            fileEncoding = "UTF-8")
  write.csv(match_avg,
            here("source_data", "match_avg.csv"),
            row.names = FALSE,
            fileEncoding = "UTF-8")
