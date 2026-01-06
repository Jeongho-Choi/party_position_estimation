# Estimating Party Positions using Random Foredt

## Author: Jeongho Choi

## Update: Jan 6th, 2026 (Latest)

# Steps

## 1. Create a Training & Test Data Set

Run the code mk_train_test_data.R

Required dataset

-   Combined_CHES_EU.rds - CHES 1999 - 2024

-   MPDataset_MPDS2025a.csv - CMP (2025 version a)

-   master_party_link.rds - Dataset that links CHES and CMP (created by me; Data_set)

Output: It will create a bunch of test and training data set for each country under rm folder (I usually zip the folder as it is too large for my laptop)

## 2. Run the Random Forest Model on Virtual Machine

I run the random forest model for the dataset created from the step 1 since it takes a very long time on my laptop.

Specific stpes

-   Transfer the whole rm folder to the vm (Argon at U of Iowa)

-   Run
