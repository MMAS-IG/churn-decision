# ==============================================================================
# GROUP 1 - DEMO: compare all course methods with our Lasso on our 80/20 split
#
# SAFE TO RUN: this script never pushes anything and never modifies the course
# repository. It copies the repository to a temporary folder, runs everything
# there, and saves the results in a new folder "group1_results" next to this script.
#
# HOW TO USE
#   1. Put this file anywhere (for example on your Desktop).
#   2. Change repo_dir below to the path of your churn-decision folder.
#   3. In RStudio: Session > Set Working Directory > To Source File Location,
#      then run:  source("group1_compare_demo.R")
#   Takes about 2 minutes. Needs: here, dplyr, ggplot2, pROC, glmnet, nnet,
#   rpart, randomForest, gbm (missing packages are installed automatically).
# ==============================================================================

repo_dir <- "C:/Users/jeff/OneDrive/Bureau/Stat/Code/churn-decision"   # <-- CHANGE THIS

for (p in c("here", "dplyr", "ggplot2", "tidyr", "pROC", "glmnet", "nnet", "rpart", "randomForest", "gbm")) {
  if (!requireNamespace(p, quietly = TRUE)) install.packages(p, repos = "https://cloud.r-project.org")
}
stopifnot("repo_dir not found: change it at the top of the script" = dir.exists(repo_dir),
          file.exists(file.path(repo_dir, "R", "01_prepare_data.R")))

results_dir <- file.path(getwd(), "group1_results")
dir.create(results_dir, showWarnings = FALSE)

# ---- 1. Temporary copy of the repository (the original is never touched) -----
work <- file.path(tempdir(), "churn-decision-group1")
unlink(work, recursive = TRUE); dir.create(work)
for (d in c("R", "data")) file.copy(file.path(repo_dir, d), work, recursive = TRUE)
file.create(file.path(work, "churn-decision.Rproj"))   # lets here() find the copy's root
dir.create(file.path(work, "figures")); dir.create(file.path(work, "output", "test_predictions"), recursive = TRUE)
old_wd <- getwd(); setwd(work)   # we come back to old_wd at the end
here::i_am("churn-decision.Rproj")

# In the COPY only: record our split seed instead of the fixed 2026.
pio <- file.path(work, "R", "compare_methods", "prediction_io.R")
txt <- readLines(pio)
txt <- sub("seed = 2026L,", "seed = getOption(\"churn.split.seed\", 2026L),", txt, fixed = TRUE)
txt <- sub("test_frac = 0.30,", "test_frac = getOption(\"churn.split.test_frac\", 0.30),", txt, fixed = TRUE)
writeLines(txt, pio)
options(churn.split.seed = 123L, churn.split.test_frac = 0.20)

library(here)
suppressPackageStartupMessages(library(glmnet))

# ---- 2. Data and OUR split: stratified 80/20, seed 123 ------------------------
source(here("R", "01_prepare_data.R"))
set.seed(123)
idx_by_class <- split(seq_len(nrow(telco)), telco$Churn)
train_rows <- unlist(lapply(idx_by_class, function(i) sort(sample(i, size = round(0.80 * length(i))))))
test_id <- sort(setdiff(seq_len(nrow(telco)), train_rows))
telco_train <- telco[train_rows, , drop = FALSE]
telco_test  <- telco[test_id, , drop = FALSE]
message("Our split: train ", nrow(telco_train), " | test ", nrow(telco_test))
source(here("R", "compare_methods", "prediction_io.R"))
split_info <- churn_split_info(telco, telco_train)

# ---- 3. Course methods, unchanged ---------------------------------------------
lpm <- lm(churn_formula, data = telco_train)
logit_mod <- glm(churn_formula, data = telco_train, family = binomial(link = "logit"))
save_test_predictions("01_linear_probability", "Linear probability", telco_test$Churn,
                      as.numeric(predict(lpm, newdata = telco_test)), test_id, split_info, "OLS linear probability model")
save_test_predictions("02_logistic", "Logistic regression", telco_test$Churn,
                      as.numeric(predict(logit_mod, newdata = telco_test, type = "response")), test_id, split_info, "Binomial GLM, logit link")
source(here("R", "neural_network", "01_fit_network.R"))
source(here("R", "trees", "01_fit_trees.R"))

# ---- 4. Our Lasso: 5 random folds (seed 456), CV deviance, two-stage search ----
X_tr <- model.matrix(churn_formula, telco_train)[, -1]
X_te <- model.matrix(churn_formula, telco_test)[, -1]
y_tr <- telco_train$Churn
set.seed(456)
foldid <- sample(rep(1:5, length.out = nrow(X_tr)))
cv1 <- cv.glmnet(X_tr, y_tr, family = "binomial", alpha = 1, foldid = foldid, type.measure = "deviance")
i1 <- which.min(cv1$cvm); acc <- which(cv1$cvm <= cv1$cvm[i1] + cv1$cvsd[i1])
fine <- exp(seq(log(cv1$lambda[max(1, min(acc) - 1)]), log(cv1$lambda[min(length(cv1$lambda), max(acc) + 1)]), length.out = 50))
cv_lasso <- cv.glmnet(X_tr, y_tr, family = "binomial", alpha = 1, foldid = foldid, lambda = fine, type.measure = "deviance")
message(sprintf("Lasso: lambda.min = %.7f (%d variables) | lambda.1se = %.7f (%d variables)",
                cv_lasso$lambda.min, cv_lasso$nzero[match(cv_lasso$lambda.min, cv_lasso$lambda)],
                cv_lasso$lambda.1se, cv_lasso$nzero[match(cv_lasso$lambda.1se, cv_lasso$lambda)]))
for (s in c("lambda.min", "lambda.1se")) {
  save_test_predictions(if (s == "lambda.min") "08_lasso_min" else "09_lasso_1se",
                        if (s == "lambda.min") "Lasso (lambda.min)" else "Lasso (lambda.1se)",
                        telco_test$Churn, as.numeric(predict(cv_lasso, newx = X_te, s = s, type = "response")),
                        test_id, split_info, paste("glmnet, alpha 1, 5-fold CV deviance, two-stage search,", s))
}

# ---- 5. Course comparison, then copy the results out of the temporary folder ---
source(here("R", "compare_methods", "01_compare_on_test.R"))
file.copy(list.files(here("output", "test_predictions"), pattern = "\\.csv$", full.names = TRUE), results_dir, overwrite = TRUE)
file.copy(file.path(here("figures"), c("compare_roc_test.png", "compare_calibration_test.png", "compare_brier_test.png")),
          results_dir, overwrite = TRUE)
setwd(old_wd)
message("\nDone. Results saved in: ", results_dir, "\nThe course repository was not modified and nothing was pushed.")
