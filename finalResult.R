library(rsample)
library(rpart)
library(rpart.plot)
library(randomForest)
library(dplyr)
library(ggplot2)
install.packages("pROC")
library(pROC)

brier_score <- function(y_true, p_pred) {
  mean((p_pred - y_true)^2)
}

log_loss <- function(y_true, p_pred) {
  p <- pmin(pmax(p_pred, 1e-6), 1 - 1e-6)
  -mean(y_true * log(p) + (1 - y_true) * log(1 - p))
}

get_tree_prob <- function(model, data) {
  as.numeric(predict(model, newdata = data, type = "prob")[, "Yes"])
}

confusion_at <- function(y, p, threshold = 0.5) {
  yhat <- as.integer(p >= threshold)
  tp <- sum(y == 1 & yhat == 1)
  tn <- sum(y == 0 & yhat == 0)
  fp <- sum(y == 0 & yhat == 1)
  fn <- sum(y == 1 & yhat == 0)
  n  <- length(y)
  data.frame(
    Threshold   = round(threshold, 3),
    Accuracy    = round((tp + tn) / n, 4),
    Sensitivity = round(ifelse((tp + fn) > 0, tp / (tp + fn), NA), 4),
    Specificity = round(ifelse((tn + fp) > 0, tn / (tn + fp), NA), 4),
    Precision   = round(ifelse((tp + fp) > 0, tp / (tp + fp), NA), 4)
  )
}

calibration_df <- function(y, p, model_name, n_bins = 10) {
  br <- unique(quantile(p, probs = seq(0, 1, length.out = n_bins + 1), na.rm = TRUE))
  if (length(br) < 3) br <- seq(min(p), max(p), length.out = 5)
  cuts <- cut(p, breaks = br, include.lowest = TRUE)
  data.frame(y = y, p = p, bin = cuts, model = model_name) %>%
    group_by(model, bin) %>%
    summarise(mean_pred = mean(p), mean_obs = mean(y), n = n(), .groups = "drop")
}


cat("--- Etape 2 : Chargement et nettoyage des donnees ---\n")

telco_raw <- read.csv(
  "C:/Users/kine/Downloads/WA_Fn-UseC_-Telco-Customer-Churn.csv",
  stringsAsFactors = FALSE,
  na.strings = c("", " ", "NA")
)

telco_raw$TotalCharges[is.na(telco_raw$TotalCharges)] <- 0
telco_raw$MultipleLines <- ifelse(telco_raw$MultipleLines == "No phone service", "No", telco_raw$MultipleLines)
for (v in c("OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies")) {
  telco_raw[[v]] <- ifelse(telco_raw[[v]] == "No internet service", "No", telco_raw[[v]])
}

telco <- telco_raw %>%
  mutate(
    Churn = factor(Churn, levels = c("No", "Yes")),
    SeniorCitizen = factor(SeniorCitizen, levels = c(0, 1), labels = c("No", "Yes"))
  ) %>%
  mutate(across(where(is.character), factor)) %>%
  select(-customerID)

set.seed(123)
telco_split <- initial_split(telco, prop = 0.80, strata = Churn)
train_data  <- training(telco_split)
test_data   <- testing(telco_split)

y_train_num <- as.numeric(train_data$Churn == "Yes")
y_test      <- as.numeric(test_data$Churn == "Yes")


cat("--- Etape 3 : Optimisation de l'arbre unique (5-Fold CV en cours, ~20 sec)... ---\n")

set.seed(123)
cv_folds <- vfold_cv(train_data, v = 5, strata = Churn)

param_grid <- expand.grid(
  minbucket  = c(5, 10, 15, 25, 40, 60, 80, 120),
  maxdepth   = c(2, 3, 4, 5, 6, 8, 12),
  split_crit = c("gini", "information"),
  stringsAsFactors = FALSE
)

cp_grid <- c(0.0005, 0.001, 0.0015, 0.002, 0.003, 0.004, 0.005, 0.0075, 0.01, 0.015, 0.02)

tree_results <- data.frame()

for (i in seq_len(nrow(param_grid))) {
  mb   <- param_grid$minbucket[i]
  md   <- param_grid$maxdepth[i]
  crit <- param_grid$split_crit[i]
  ms   <- 3 * mb
  
  fold_briers <- matrix(NA, nrow = 5, ncol = length(cp_grid))
  
  for (k in 1:5) {
    f_train <- analysis(cv_folds$splits[[k]])
    f_val   <- assessment(cv_folds$splits[[k]])
    y_fval  <- as.numeric(f_val$Churn == "Yes")
    
    grown_k <- rpart(
      Churn ~ ., data = f_train, method = "class",
      parms = list(split = crit),
      control = rpart.control(cp = 0.0005, xval = 0, minbucket = mb, minsplit = ms, maxdepth = md)
    )
    
    for (j in seq_along(cp_grid)) {
      pruned_k <- prune(grown_k, cp = cp_grid[j])
      p_k      <- get_tree_prob(pruned_k, f_val)
      fold_briers[k, j] <- brier_score(y_fval, p_k)
    }
  }
  
  mean_briers <- colMeans(fold_briers)
  
  ref_tree <- rpart(
    Churn ~ ., data = train_data, method = "class",
    parms = list(split = crit),
    control = rpart.control(cp = 0.0005, xval = 0, minbucket = mb, minsplit = ms, maxdepth = md)
  )
  
  for (j in seq_along(cp_grid)) {
    pruned_ref <- prune(ref_tree, cp = cp_grid[j])
    n_leaves   <- sum(pruned_ref$frame$var == "<leaf>")
    
    tree_results <- rbind(tree_results, data.frame(
      minbucket  = mb,
      maxdepth   = md,
      split_crit = crit,
      cp         = cp_grid[j],
      n_leaves   = n_leaves,
      cv_brier   = mean_briers[j]
    ))
  }
}

tree_results <- tree_results %>%
  distinct(n_leaves, split_crit, minbucket, maxdepth, .keep_all = TRUE) %>%
  arrange(cv_brier, n_leaves, desc(cp))

cat("\n--- Top 10 des meilleures formes d'arbres (Validation Croisee 5-Fold) ---\n")
print(head(tree_results, 10))


cat("--- Etape 4 : Generation des graphiques de l'arbre ---\n")

p1 <- ggplot(tree_results, aes(x = n_leaves, y = cv_brier, color = factor(minbucket))) +
  geom_point(alpha = 0.4) +
  geom_line(stat = "summary", fun = min, linewidth = 1) +
  labs(
    title = "Impact de la forme de l'arbre sur l'erreur (5-Fold CV)",
    x = "Nombre de feuilles finales (Complexite de l'arbre)",
    y = "CV Brier Score (Plus bas = Meilleur)",
    color = "Minbucket"
  ) +
  theme_minimal()
print(p1)

best_params <- tree_results[1, ]
cat("\nParametres retenus pour l'Arbre Unique Optimal :\n")
print(best_params)

best_tree_raw <- rpart(
  Churn ~ ., data = train_data, method = "class",
  parms = list(split = best_params$split_crit),
  control = rpart.control(
    cp = 0.0005, xval = 0,
    minbucket = best_params$minbucket,
    minsplit  = 3 * best_params$minbucket,
    maxdepth  = best_params$maxdepth
  )
)
final_best_tree <- prune(best_tree_raw, cp = best_params$cp)

compact_tree <- rpart(
  Churn ~ ., data = train_data, method = "class",
  control = rpart.control(cp = 0.005, maxdepth = 3, minbucket = 50)
)

par(mfrow = c(1, 2))
rpart.plot(final_best_tree, 
           main = paste("Arbre Optimal (", sum(final_best_tree$frame$var == "<leaf>"), "feuilles)"),
           extra = 104, box.palette = "BuRd", fallen.leaves = TRUE)

rpart.plot(compact_tree, 
           main = "Arbre Compact (Maxdepth = 3)",
           extra = 104, box.palette = "BuRd", fallen.leaves = TRUE)
par(mfrow = c(1, 1))


cat("--- Etape 5 : Recherche du meilleur Bagging (OOB Brier) ---\n")

q_covariates <- ncol(train_data) - 1

bag_grid <- expand.grid(
  nodesize  = c(10, 15, 20, 30, 40, 50),
  samp_frac = c(0.60, 0.80, 1.00)
)

bag_results <- data.frame()

for (i in seq_len(nrow(bag_grid))) {
  ns   <- bag_grid$nodesize[i]
  frac <- bag_grid$samp_frac[i]
  ss   <- floor(frac * nrow(train_data))
  
  cat("  -> Test Bagging : nodesize =", ns, "| samp_frac =", frac, "\n")
  set.seed(123)
  
  bag_fit <- randomForest(
    Churn ~ .,
    data     = train_data,
    ntree    = 500,
    mtry     = q_covariates,
    nodesize = ns,
    sampsize = ss,
    replace  = TRUE
  )
  
  p_oob     <- bag_fit$votes[, "Yes"]
  oob_brier <- brier_score(y_train_num[!is.na(p_oob)], p_oob[!is.na(p_oob)])
  
  bag_results <- rbind(bag_results, data.frame(
    nodesize  = ns,
    samp_frac = frac,
    oob_brier = round(oob_brier, 5)
  ))
}

bag_results <- bag_results %>% arrange(oob_brier)
print(head(bag_results, 10))


cat("--- Etape 6 : Evaluation finale complete sur le Test Set ---\n")

best_ns   <- bag_results$nodesize[1]
best_frac <- bag_results$samp_frac[1]
best_ss   <- floor(best_frac * nrow(train_data))

set.seed(123)
final_bag_model <- randomForest(
  Churn ~ .,
  data     = train_data,
  ntree    = 500,
  mtry     = q_covariates,
  nodesize = best_ns,
  sampsize = best_ss,
  replace  = TRUE
)

p_test_compact_tree <- get_tree_prob(compact_tree, test_data)
p_test_best_tree    <- get_tree_prob(final_best_tree, test_data)
p_test_bagging      <- as.numeric(predict(final_bag_model, newdata = test_data, type = "prob")[, "Yes"])

roc_compact <- roc(y_test, p_test_compact_tree, quiet = TRUE)
roc_best    <- roc(y_test, p_test_best_tree, quiet = TRUE)
roc_bag     <- roc(y_test, p_test_bagging, quiet = TRUE)

final_comparison <- data.frame(
  Modele = c("1. Arbre Unique (Compact)", 
             "2. Arbre Unique (Optimal CV)", 
             "3. Bagging Optimal"),
  Parametres_Retenus = c(
    "maxdepth = 3, minbucket = 50",
    paste0("maxdepth = ", best_params$maxdepth, ", minbucket = ", best_params$minbucket, 
           ", split = ", best_params$split_crit, ", feuilles = ", sum(final_best_tree$frame$var == "<leaf>")),
    paste0("M = 500, nodesize = ", best_ns, ", samp_frac = ", best_frac)
  ),
  Test_Brier = round(c(
    brier_score(y_test, p_test_compact_tree),
    brier_score(y_test, p_test_best_tree),
    brier_score(y_test, p_test_bagging)
  ), 5),
  Test_LogLoss = round(c(
    log_loss(y_test, p_test_compact_tree),
    log_loss(y_test, p_test_best_tree),
    log_loss(y_test, p_test_bagging)
  ), 4),
  Test_AUC = round(c(
    as.numeric(auc(roc_compact)),
    as.numeric(auc(roc_best)),
    as.numeric(auc(roc_bag))
  ), 4)
)

print(final_comparison)

thr_rate <- mean(y_train_num)
cat("\n--- Metriques de classification (Seuil 0.5 vs Taux moyen", round(thr_rate, 3), ") ---\n")
conf_table <- rbind(
  cbind(Modele = "Arbre Optimal", confusion_at(y_test, p_test_best_tree, 0.5)),
  cbind(Modele = "Bagging",       confusion_at(y_test, p_test_bagging,   0.5)),
  cbind(Modele = "Arbre Optimal", confusion_at(y_test, p_test_best_tree, thr_rate)),
  cbind(Modele = "Bagging",       confusion_at(y_test, p_test_bagging,   thr_rate))
)
print(conf_table)

roc_df <- rbind(
  data.frame(model = "Arbre Compact", fpr = 1 - roc_compact$specificities, tpr = roc_compact$sensitivities),
  data.frame(model = "Arbre Optimal", fpr = 1 - roc_best$specificities,    tpr = roc_best$sensitivities),
  data.frame(model = "Bagging",       fpr = 1 - roc_bag$specificities,     tpr = roc_bag$sensitivities)
)
p_roc <- ggplot(roc_df, aes(x = fpr, y = tpr, colour = model)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey50") +
  geom_line(linewidth = 1) +
  coord_equal() +
  labs(title = "Courbes ROC sur le Test Set", x = "1 - Specificity (FPR)", y = "Sensitivity (TPR)", colour = NULL) +
  theme_minimal()
print(p_roc)

cal_df <- rbind(
  calibration_df(y_test, p_test_best_tree, "Arbre Optimal", n_bins = 10),
  calibration_df(y_test, p_test_bagging,   "Bagging",       n_bins = 10)
)
p_cal <- ggplot(cal_df, aes(x = mean_pred, y = mean_obs, colour = model)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey50") +
  geom_point(size = 2.5) +
  geom_line(linewidth = 1) +
  labs(title = "Calibration sur le Test Set (Reliability Diagram)", x = "Probabilite moyenne predite", y = "Taux de Churn observe", colour = NULL) +
  theme_minimal()
print(p_cal)
