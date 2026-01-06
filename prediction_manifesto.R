# 1. Set-up ====================================================================
## 1.1 Call the library
library(caret)
library(randomForest) # New (random forest)
library(rio)
library(dplyr)
library(here)

rm(list=ls())
dir <-getwd()

if(!file.exists(here("rm"))){unzip("rm.zip", exdir = "rm")}
source(here("findCorrelation_JH.R"))

#Some vectors are too big for calculating correlation
bigcor_complete <- function(x, blocksize = 100, verbose = TRUE) {
  # x: matrix or data.frame
  # blocksize: number of columns per block
  x <- as.matrix(x)
  
  # complete.cases
  x_complete <- x[complete.cases(x), ]
  
  # Calculate correlation
  p <- ncol(x_complete)
  result <- matrix(NA, p, p)
  
  for (i in seq(1, p, by = blocksize)) {
    for (j in seq(i, p, by = blocksize)) {
      i_idx <- i:min(i + blocksize - 1, p)
      j_idx <- j:min(j + blocksize - 1, p)
      
      sub_cor <- cor(x_complete[, i_idx, drop = FALSE],
                     x_complete[, j_idx, drop = FALSE],
                     use = "everything")
      
      result[i_idx, j_idx] <- sub_cor
      result[j_idx, i_idx] <- t(sub_cor)
      
      if (verbose) cat("Block", i, "-", j, "done\n")
    }
  }
  
  colnames(result) <- colnames(x)
  rownames(result) <- colnames(x)
  
  return(result)
}

# Two Different versions of Training Data
# match_avg   - Average CHES evaluations if there are multiple CHES evaluations for one manifesto
# match_close - Pick the CHES evaluation that is the closest to a manifesto publication date
types<- c("match_avg", "match_close")

for (type in types){
  prediction_list <- list()
  performance <-data.frame()
  
  #Set the type
  all_data<-import(paste0(dir, "/rm/", type, "/train_test_summary.csv"))
  # Save a per-file training size snapshot before any filtering
  dir.create(here("rm", type), recursive = TRUE, showWarnings = FALSE)
  train_count_summary <- all_data %>%
    select(country, language, target_ches, train_number, test_number, prob_value,
           corres_train, corres_test)
  write.csv(train_count_summary,
            file = here("rm", type, "train_count_summary.csv"),
            row.names = FALSE)
  
    #drop the row with prob_value is zero as it has no train data
    all_data <-all_data %>% filter(!prob_value %in% c(0,1)) %>% 
      filter(train_number >1) #You can set the threshold for a required number of training data
  
  for (i in 1:nrow(all_data)) {
    print(i)
    print(all_data[i,"corres_train"])
    train_data<-readRDS(paste0(dir, "/", all_data[i,"corres_train"]))
    
    #Check if it is a wrong match
    if (gsub("train", "prediction", all_data[i,"corres_train"]) != gsub("test", "prediction", all_data[i,"corres_test"])) {
      stop("Something wrong")
    }
    
    train_data<-as.matrix(train_data)
    df_train_data <- as.data.frame(train_data)  # so we can check its dimension
    
    if (nrow(df_train_data)<=1 | length(unique(train_data[,1]))==1){
      print("This train has one row or train data has only one value")
    } else {
      # Remove zero variance predictors
      zv <- apply(train_data, 2, function(x) length(unique(x)) == 1)
      dfr <- train_data[, !zv]
      n=length(colnames(dfr))
      
      #Calculate correlation matrix
      correlationMatrix <- bigcor_complete(dfr[, 2:n], blocksize = 500, verbose = FALSE) # Exclude y
      
      #Find attributes that are highly correlated
      highlyCorrelated <- findCorrelation_JH(correlationMatrix, cutoff = 0.75)
      if (!any(highlyCorrelated == 1)) {highlyCorrelated <- c(highlyCorrelated, 1)}
      
      #Drop correlated variables
      important_var<-colnames(train_data[,-highlyCorrelated])
      
      #Create a new train data with uncorrelated vars
      ches_target <- train_data[,1]
      train_data<-train_data[,important_var, drop=FALSE]
      train_data<-cbind(ches_target, train_data)
      
      #Use recursive feature elimination
      # Set RFE control
      ctrl = rfeControl(functions = rfFuncs, # random forest
                        method = "repeatedcv", # repeated cv
                        repeats = 5, # number of repeats
                        number = 10,  # number of folds
                        saveDetails = TRUE)
      
      # Set a sequence of feature-space sizes to search over:
      # sizes = unique(floor(seq(2, ncol(train_data)*.5, by = 5))) # Too big (Hit the memory limit)
      num_features <- ncol(train_data) - 1  # exclude target column
      sqrt_cap <- sqrt(num_features)
      
      if (num_features <= 5000) {
        sizes <- unique(floor(seq(2, sqrt_cap, by = 5)))
      } else {
        sizes <- unique(floor(seq(2, sqrt_cap, by = 10)))
      }
      
      # Use caret's rfe function to fit RF models to these different feature spaces
      set.seed(1)
      rfeResults = rfe(x = train_data[,-1], y = train_data[,1],
                       sizes = sizes,   # Set the number of features we will look over
                       ntree = 100,
                       rfeControl = ctrl)    
      #Evaluate results
      #rfeResults
      rfeResults$results
      
      # Print the results visually
      # ggplot(data = rfeResults, metric = "RMSE") + theme_bw()    # Blue dot represents the optimal solution
      # ggplot(data = rfeResults, metric = "Rsquared") + theme_bw()
      
      # Extract best model's performance from rfeResults
      best_row <- rfeResults$results[which.min(rfeResults$results$RMSE), ]
      
      # Make it look like postResample's output
      summary <- data.frame(
        num_feature = best_row$Variables,
        RMSE = best_row$RMSE,
        Rsquared = best_row$Rsquared,
        MAE = best_row$MAE
      )
      
      prediction_train <- predict(rfeResults, train_data[,-1])
      prediction_train<-cbind(train_data[,1],prediction_train)
      colnames(prediction_train)<-c("obs", "predicted")
      
      # Post prediction (for full sample -> It tends to overrate the performance of the model.)
      # summary<-postResample(predict(rfeResults, train_data[,-1]), train_data[,1])
      # summary<-as.data.frame(summary)
      # print(summary)
      
      # Print the selected features from the best performance model
      selected<-predictors(rfeResults)
      
      #Test
      test_data <-readRDS(paste0(dir, "/", all_data[i,"corres_test"]))
      if (is.null(nrow(test_data))){
        col_name <- names(test_data)
        test_data <-as.matrix(t(test_data))
        names(test_data) <- col_name
        
      } else test_data<-as.matrix(test_data) # Test data becomes numeric when it has one value
      
      #Assign the 0 to the ches_value
      test_data[,1]<-0
      a<-c("ches_target", selected)
      test_data<-test_data[, a, drop =FALSE]
      
      prediction_test<-predict(rfeResults, test_data[,-1, drop=FALSE])
      test_data[,1]<-NA
      prediction_test<-cbind(test_data[,1], prediction_test)
      colnames(prediction_test)<-c("obs", "predicted")
      
      prediction_all<-rbind(prediction_train, prediction_test)
      prediction_all<-as.data.frame(prediction_all)
      prediction_all<-tibble::rownames_to_column(prediction_all, "target_doc_id")
      
      prediction_all <- prediction_all %>% 
        mutate(target_doc_id = if_else(target_doc_id=="ches_target", "Dropped", target_doc_id))
      
      #Save
      save_path<-gsub("train", "prediction", all_data[i,"corres_train"])
      save_path2<-gsub("train", "summary", all_data[i,"corres_train"])
      
      saveRDS(prediction_all, file = paste0(dir,"/",save_path)) #Train value & Predicted value
      saveRDS(summary, file = paste0(dir, "/",save_path2))      #Summary of the performance
      
      #Store them into a meta file
      name_country  <- all_data$country[i]
      name_ches     <- all_data$target_ches[i]
      name_language <- all_data$language[i]
      
      list_name <- paste0(name_country, "_", name_ches, "_", name_language)
      prediction_list[[list_name]]<-prediction_all
      
      new_row <- data.frame(
        country = name_country,
        target_ches = name_ches,
        language = name_language,
        num_feature = summary$num_feature,
        RMSE = summary$RMSE,
        Rsquared = summary$Rsquared,
        MAE = summary$MAE
      )
      performance <- rbind(performance, new_row)
    }
  }
    saveRDS(prediction_list, file = here("rm", type,"prediction_summary.rds"))
    
    performance <- performance %>% filter(!is.na(country))
    all_data2 <- all_data %>% left_join(performance, by=c("country", "target_ches", "language"))
    saveRDS(all_data2, file = here("rm", type,"performance_summary.rds"))
}


