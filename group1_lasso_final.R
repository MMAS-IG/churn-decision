################################################################################
# TELCO CUSTOMER CHURN - GROUP 1: PENALISATION (LASSO) vs ORDINARY LOGISTIC GLM
# STAT0800-1 Models and Methods in Applied Statistics
# Dion Louann, Kosak Mirac, Simon Charles, Vanhees Jeff
#
# Design: stratified 80/20 split (seed 123); 5 random folds inside the 80% (seed 456);
# lambda chosen by 5-fold CV binomial deviance with a two-stage (broad -> focused)
# loss-guided search; lambda.min and lambda.1se compared with the GLM on the 20% test set.
# Outputs: ./out (csv + log) and ./figures (png).
################################################################################
for (p in c("pROC", "glmnet", "car")) {
  if (!requireNamespace(p, quietly = TRUE)) install.packages(p, repos = "https://cloud.r-project.org")
  suppressPackageStartupMessages(library(p, character.only = TRUE))
}
dir.create("out", showWarnings = FALSE); dir.create("figures", showWarnings = FALSE)
w <- function(x, f) write.csv(x, file.path("out", f), row.names = TRUE)

# ---- 1. DATA -------------------------------------------------------------------
telco <- read.csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv", stringsAsFactors = FALSE, na.strings = c("NA", "", " "))
cat("\n== 1. DATA ==\n"); cat("Rows:", nrow(telco), "| columns:", ncol(telco), "| duplicates:", sum(duplicated(telco)),
    "| missing TotalCharges:", sum(is.na(telco$TotalCharges)), "(tenure of these:", unique(telco$tenure[is.na(telco$TotalCharges)]), ")\n")
telco$TotalCharges[is.na(telco$TotalCharges) & telco$tenure == 0] <- 0
telco$customerID <- NULL
telco$SeniorCitizen <- factor(telco$SeniorCitizen, levels = c(0, 1), labels = c("No", "Yes"))
cat_cols <- c("gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
              "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
              "PaperlessBilling", "PaymentMethod", "Churn")
telco[cat_cols] <- lapply(telco[cat_cols], factor)
print(table(telco$Churn)); print(round(100 * prop.table(table(telco$Churn)), 2))
cat("Churn rate (%) by Contract / InternetService / PaymentMethod / TechSupport:\n")
for (v in c("Contract", "InternetService", "PaymentMethod", "TechSupport")) print(round(100 * prop.table(table(telco[[v]], telco$Churn), 1)[, "Yes"], 2))
cat("Quartiles of tenure and MonthlyCharges by churn status:\n")
print(aggregate(cbind(tenure, MonthlyCharges) ~ Churn, telco, function(x) round(quantile(x, c(.25, .5, .75)), 2)))
cat("cor(TotalCharges, tenure*MonthlyCharges) =", round(cor(telco$TotalCharges, telco$tenure * telco$MonthlyCharges), 4), "\n")
print(round(cor(telco[, c("tenure", "MonthlyCharges", "TotalCharges")]), 4))

# ---- 2. SPLIT AND FOLDS ----------------------------------------------------------
# Base-R equivalent of rsample::initial_split(telco, prop = 0.8, strata = Churn) with seed 123:
# same rows AND same row order (non-churners first, then churners, each sorted), so the
# fold assignment below gives exactly the same folds as the rsample-based script.
set.seed(123)
idx_by_class <- split(seq_len(nrow(telco)), telco$Churn)
train_idx <- unlist(lapply(idx_by_class, function(i) sort(sample(i, size = round(0.80 * length(i))))))
train <- telco[train_idx, ]; test <- telco[-train_idx, ]
recode <- function(df) { for (v in c("MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"))
  df[[paste0(v, "_binary")]] <- factor(ifelse(df[[v]] == "Yes", "Yes", "No"), levels = c("No", "Yes")); df }
train <- recode(train); test <- recode(test)
set.seed(456); nfolds <- 5
foldid <- sample(rep(1:nfolds, length.out = nrow(train)))
cat("\n== 2. SPLIT ==\ntrain", nrow(train), "(churn", round(100 * mean(train$Churn == "Yes"), 2), "%) | test", nrow(test),
    "(churn", round(100 * mean(test$Churn == "Yes"), 2), "%)\n")
fold_diag <- data.frame(Fold = 1:5, n = as.vector(table(foldid)), Churners = as.vector(tapply(train$Churn == "Yes", foldid, sum)),
                        Churn_rate = round(100 * as.vector(tapply(train$Churn == "Yes", foldid, mean)), 2))
print(fold_diag, row.names = FALSE); w(fold_diag, "fold_diagnostics.csv")

f_full <- Churn ~ gender + SeniorCitizen + Partner + Dependents + tenure + PhoneService + MultipleLines_binary +
  InternetService + OnlineSecurity_binary + OnlineBackup_binary + DeviceProtection_binary + TechSupport_binary +
  StreamingTV_binary + StreamingMovies_binary + Contract + PaperlessBilling + PaymentMethod + MonthlyCharges + TotalCharges
f_nt <- update(f_full, . ~ . - TotalCharges)

metrics <- function(p, y, thr = 0.5) {   # y: 0/1
  yh <- as.integer(p >= thr); TP <- sum(yh == 1 & y == 1); TN <- sum(yh == 0 & y == 0); FP <- sum(yh == 1 & y == 0); FN <- sum(yh == 0 & y == 1)
  sens <- TP / (TP + FN); prec <- if (TP + FP > 0) TP / (TP + FP) else NA; pc <- pmin(pmax(p, 1e-6), 1 - 1e-6)
  c(AUC = as.numeric(auc(roc(y, p, levels = c(0, 1), direction = "<", quiet = TRUE))), Brier = mean((p - y)^2),
    LogLoss = -mean(y * log(pc) + (1 - y) * log(1 - pc)), Accuracy = (TP + TN) / length(y), Sensitivity = sens,
    Specificity = TN / (TN + FP), Precision = prec, F1 = 2 * prec * sens / (prec + sens), TP = TP, FP = FP, FN = FN, TN = TN)
}

# ---- 3. ORDINARY GLM: 5-FOLD CV, STABILITY, FINAL FIT --------------------------
y_tr <- as.integer(train$Churn == "Yes"); y_te <- as.integer(test$Churn == "Yes")
cv_glm <- t(sapply(1:5, function(k) { m <- glm(f_full, data = train[foldid != k, ], family = binomial)
  p <- predict(m, train[foldid == k, ], type = "response"); c(metrics(p, y_tr[foldid == k])[c(1:2, 4:8)], coef(m)) }))
cat("\n== 3. GLM 5-FOLD CV (validation folds) ==\n")
cat("Per fold:\n"); print(round(cv_glm[, 1:7], 4)); w(round(cv_glm[, 1:7], 4), "glm_cv_per_fold.csv")
glm_cv_summary <- rbind(Mean = colMeans(cv_glm[, 1:7]), SD = apply(cv_glm[, 1:7], 2, sd), Min = apply(cv_glm[, 1:7], 2, min), Max = apply(cv_glm[, 1:7], 2, max))
print(round(glm_cv_summary, 4)); w(round(glm_cv_summary, 4), "glm_cv_summary.csv")
cf <- cv_glm[, -(1:7)]
stab <- data.frame(Mean = colMeans(cf), SD = apply(cf, 2, sd), Min = apply(cf, 2, min), Max = apply(cf, 2, max))
cat("Coefficient stability across the 5 fold fits (selected terms):\n")
print(round(stab[c("tenure", "ContractTwo year", "ContractOne year", "InternetServiceFiber optic", "PhoneServiceYes", "StreamingTV_binaryYes", "MonthlyCharges", "TotalCharges"), ], 5))
w(round(stab, 5), "glm_cv_coef_stability.csv")

glm_full <- glm(f_full, data = train, family = binomial); glm_nt <- glm(f_nt, data = train, family = binomial)

# ---- 4. COLLINEARITY: WHY PENALISE (VIF/GVIF printed as a diagnostic only) -------
cat("\n== 4. COLLINEARITY ==\n")
vif3 <- function(d) sapply(names(d), function(v) 1 / (1 - summary(lm(reformulate(setdiff(names(d), v), v), d))$r.squared))
cat("VIF (3 numeric, train) with TC:", round(vif3(train[, c("tenure", "MonthlyCharges", "TotalCharges")]), 2),
    "| without TC:", round(vif3(train[, c("tenure", "MonthlyCharges")]), 2), "\n")
g1 <- car::vif(glm_full); g2 <- car::vif(glm_nt)
gv <- data.frame(Df = g1[, 2], GVIF_with_TC = round(g1[, 1], 1), GVIF_without_TC = round(g2[match(rownames(g1), rownames(g2)), 1], 1))
gv <- gv[order(-gv$GVIF_with_TC), ]; print(gv); w(gv, "gvif.csv")
cat("R2(MonthlyCharges ~ service indicators) =", round(summary(lm(MonthlyCharges ~ PhoneService + MultipleLines_binary + InternetService +
  OnlineSecurity_binary + OnlineBackup_binary + DeviceProtection_binary + TechSupport_binary + StreamingTV_binary + StreamingMovies_binary, train))$r.squared, 4), "\n")
s1 <- summary(glm_full)$coefficients; s2 <- summary(glm_nt)$coefficients
cat("tenure: beta", round(s1["tenure", 1], 5), "SE", round(s1["tenure", 2], 5), "-> without TC beta", round(s2["tenure", 1], 5), "SE", round(s2["tenure", 2], 5), "\n")
cat("MonthlyCharges: beta", round(s1["MonthlyCharges", 1], 5), "SE", round(s1["MonthlyCharges", 2], 5), "p", signif(s1["MonthlyCharges", 4], 3),
    "| TotalCharges: beta", signif(s1["TotalCharges", 1], 3), "p", signif(s1["TotalCharges", 4], 3), "\n")
or_tab <- function(s) data.frame(Beta = s[, 1], OR = exp(s[, 1]), Low = exp(s[, 1] - 1.96 * s[, 2]), High = exp(s[, 1] + 1.96 * s[, 2]), p = s[, 4])
cat("Odds ratios, GLM WITHOUT TotalCharges:\n"); print(round(or_tab(s2)[-1, ], 4)); w(round(or_tab(s2), 5), "odds_ratios_no_TC.csv")
w(round(or_tab(s1), 5), "odds_ratios_full.csv")

# ---- 5. LASSO: TWO-STAGE LAMBDA SEARCH -------------------------------------------
X_tr <- model.matrix(f_full, train)[, -1]; X_te <- model.matrix(f_full, test)[, -1]
cat("\n== 5. LASSO == design columns:", ncol(X_tr), "\n")
fit_path <- glmnet(X_tr, y_tr, family = "binomial", alpha = 1, standardize = TRUE)
cv1 <- cv.glmnet(X_tr, y_tr, family = "binomial", alpha = 1, foldid = foldid, type.measure = "deviance")
i1 <- which.min(cv1$cvm); thr <- cv1$cvm[i1] + cv1$cvsd[i1]; acc <- which(cv1$cvm <= thr)
cat(sprintf("Stage 1 (broad): %d lambdas from %.6f to %.8f\n", length(cv1$lambda), max(cv1$lambda), min(cv1$lambda)))
cat(sprintf("  lambda.min = %.8f (index %d/%d), CV dev = %.7f, SE = %.7f, nonzero = %d\n", cv1$lambda.min, i1, length(cv1$lambda), cv1$cvm[i1], cv1$cvsd[i1], cv1$nzero[i1]))
j1 <- match(cv1$lambda.1se, cv1$lambda)
cat(sprintf("  lambda.1se = %.8f (index %d), CV dev = %.7f, nonzero = %d\n", cv1$lambda.1se, j1, cv1$cvm[j1], cv1$nzero[j1]))
cat(sprintf("  one-SE threshold = %.7f ; %d of %d lambdas acceptable, indices %d..%d (%.8f .. %.8f)\n",
            thr, length(acc), length(cv1$lambda), min(acc), max(acc), cv1$lambda[max(acc)], cv1$lambda[min(acc)]))
cat("  weak-penalty side reaches the END of the default grid:", max(acc) == length(cv1$lambda), "\n")
# Is the region really bounded on the weak-penalty side? Extend the grid downwards.
lam_ext <- exp(seq(log(max(cv1$lambda)), log(max(cv1$lambda) * 1e-6), length.out = 200))
cvx <- cv.glmnet(X_tr, y_tr, family = "binomial", alpha = 1, foldid = foldid, lambda = lam_ext)
ix <- which.min(cvx$cvm); accx <- which(cvx$cvm <= cvx$cvm[ix] + cvx$cvsd[ix])
cat(sprintf("Extended grid check (down to %.2e): lambda.min = %.6f, CV dev %.7f; acceptable down to the smallest lambda tested: %s ; CV dev at lambda=%.1e: %.7f\n",
            min(lam_ext), cvx$lambda.min, cvx$cvm[ix], max(accx) == length(lam_ext), min(lam_ext), tail(cvx$cvm, 1)))
up <- max(1, min(acc) - 1); lo <- min(length(cv1$lambda), max(acc) + 1)
fine <- exp(seq(log(cv1$lambda[up]), log(cv1$lambda[lo]), length.out = 50))
cat(sprintf("Stage 2 (focused): 50 log-spaced lambdas from %.8f to %.8f\n", max(fine), min(fine)))
cv2 <- cv.glmnet(X_tr, y_tr, family = "binomial", alpha = 1, foldid = foldid, lambda = fine, type.measure = "deviance", keep = TRUE)
m2 <- match(cv2$lambda.min, cv2$lambda); s2i <- match(cv2$lambda.1se, cv2$lambda)
sel <- data.frame(Stage = c("Broad", "Broad", "Focused", "Focused"), Rule = rep(c("lambda.min", "lambda.1se"), 2),
                  Lambda = c(cv1$lambda.min, cv1$lambda.1se, cv2$lambda.min, cv2$lambda.1se),
                  Index = c(i1, j1, m2, s2i), CV_deviance = c(cv1$cvm[i1], cv1$cvm[j1], cv2$cvm[m2], cv2$cvm[s2i]),
                  CV_SE = c(cv1$cvsd[i1], cv1$cvsd[j1], cv2$cvsd[m2], cv2$cvsd[s2i]),
                  Nonzero = c(cv1$nzero[i1], cv1$nzero[j1], cv2$nzero[m2], cv2$nzero[s2i]))
print(sel, row.names = FALSE, digits = 7); w(sel, "lambda_selection.csv")
# Out-of-fold verification (fit.preval holds logits)
oof <- sapply(c(m2, s2i), function(i) { p <- pmin(pmax(plogis(cv2$fit.preval[, i]), 1e-15), 1 - 1e-15)
  d <- -2 * (y_tr * log(p) + (1 - y_tr) * log(1 - p)); fd <- tapply(d, foldid, mean); c(fd, Weighted = weighted.mean(fd, table(foldid)), cvglmnet = cv2$cvm[i]) })
colnames(oof) <- c("lambda.min", "lambda.1se"); cat("Fold-level out-of-fold deviance (verification):\n"); print(round(oof, 6)); w(round(oof, 7), "oof_deviance_check.csv")
# Range table: deviance and number of variables along the path (for the 'range of lambda' discussion)
pick <- unique(round(seq(1, length(cv1$lambda), length.out = 12)))
rng <- data.frame(Lambda = cv1$lambda[pick], CV_deviance = cv1$cvm[pick], CV_SE = cv1$cvsd[pick], Nonzero = cv1$nzero[pick], Within_1SE = cv1$cvm[pick] <= thr)
print(rng, row.names = FALSE, digits = 5); w(rng, "lambda_range_table.csv")

# Coefficients
cm <- coef(cv2, s = "lambda.min"); c1 <- coef(cv2, s = "lambda.1se")
coefs <- data.frame(GLM_full = coef(glm_full), GLM_no_TC = c(coef(glm_nt), TotalCharges = 0)[names(coef(glm_full))],
                    Lasso_min = as.numeric(cm), Lasso_1se = as.numeric(c1)); rownames(coefs) <- rownames(cm)
coefs$SE_GLM_full <- c(s1[, 2]); coefs$p_GLM_full <- c(s1[, 4])
cat("\nCoefficients:\n"); print(round(coefs, 5)); w(round(coefs, 6), "coefficients.csv")
lasso_or <- data.frame(OR_GLM_no_TC = exp(coefs$GLM_no_TC), OR_Lasso_min = exp(coefs$Lasso_min), OR_Lasso_1se = exp(coefs$Lasso_1se), row.names = rownames(coefs))[-1, ]
cat("\nOdds ratios exp(beta) (1 = removed by the Lasso):\n"); print(round(lasso_or, 3)); w(round(lasso_or, 4), "odds_ratios_lasso.csv")
cat("Removed at lambda.min:", paste(rownames(cm)[-1][as.numeric(cm)[-1] == 0], collapse = ", "), "\n")
cat("Removed at lambda.1se:", paste(rownames(c1)[-1][as.numeric(c1)[-1] == 0], collapse = ", "), "\n")

# ---- 6. TEST SET ----------------------------------------------------------------
probs <- list(GLM_full = as.numeric(predict(glm_full, test, type = "response")),
              GLM_no_TC = as.numeric(predict(glm_nt, test, type = "response")),
              Lasso_min = as.numeric(predict(cv2, X_te, s = "lambda.min", type = "response")),
              Lasso_1se = as.numeric(predict(cv2, X_te, s = "lambda.1se", type = "response")))
r50 <- t(sapply(probs, metrics, y = y_te, thr = 0.5))   # common cutoff 0.50 for all groups
nz <- c(23, 22, sum(as.numeric(cm)[-1] != 0), sum(as.numeric(c1)[-1] != 0))
cat("\n== 6. TEST SET (n =", length(y_te), ") ==\nBaseline accuracy (always No):", round(mean(y_te == 0), 4),
    "| constant-forecast Brier:", round(mean((mean(y_tr) - y_te)^2), 4), "\n")
cat("tau = 0.50\n"); print(round(cbind(Predictors = nz, r50), 4))
w(round(r50, 5), "test_tau050.csv")
rocs <- lapply(probs, function(p) roc(y_te, p, levels = c(0, 1), direction = "<", quiet = TRUE))
cat("AUC 95% DeLong CI:\n"); print(round(t(sapply(rocs, function(r) as.numeric(ci.auc(r, method = "delong")))), 4))
dl <- t(sapply(names(rocs)[-1], function(m) c(dAUC = as.numeric(auc(rocs$GLM_full) - auc(rocs[[m]])),
  p = roc.test(rocs$GLM_full, rocs[[m]], method = "delong", paired = TRUE)$p.value)))
dl <- rbind(dl, Lasso_min_vs_1se = c(as.numeric(auc(rocs$Lasso_min) - auc(rocs$Lasso_1se)), roc.test(rocs$Lasso_min, rocs$Lasso_1se, method = "delong", paired = TRUE)$p.value))
cat("Paired DeLong tests (GLM_full minus model):\n"); print(round(dl, 4)); w(round(dl, 5), "delong.csv")
set.seed(2028); B <- 2000; bi <- replicate(B, sample.int(length(y_te), replace = TRUE))
bd <- function(a, b) { d <- (probs[[a]] - y_te)^2 - (probs[[b]] - y_te)^2; bb <- colMeans(matrix(d[bi], nrow = length(y_te))); c(diff = mean(d), quantile(bb, c(.025, .975))) }
bdt <- rbind(`GLM_full - Lasso_min` = bd("GLM_full", "Lasso_min"), `GLM_full - Lasso_1se` = bd("GLM_full", "Lasso_1se"), `Lasso_min - Lasso_1se` = bd("Lasso_min", "Lasso_1se"))
cat("Paired Brier differences (95% bootstrap CI):\n"); print(signif(bdt, 3)); w(bdt, "brier_diff.csv")

best <- data.frame(Criterion = c("AUC", "Brier", "Log loss", "Accuracy (0.50)", "Sensitivity (0.50)", "Specificity (0.50)", "F1 (0.50)", "Fewest predictors"),
  Best = c(names(which.max(r50[, "AUC"])), names(which.min(r50[, "Brier"])), names(which.min(r50[, "LogLoss"])), names(which.max(r50[, "Accuracy"])),
           names(which.max(r50[, "Sensitivity"])), names(which.max(r50[, "Specificity"])), names(which.max(r50[, "F1"])), "Lasso_1se"),
  Value = c(max(r50[, "AUC"]), min(r50[, "Brier"]), min(r50[, "LogLoss"]), max(r50[, "Accuracy"]), max(r50[, "Sensitivity"]), max(r50[, "Specificity"]),
            max(r50[, "F1"]), min(nz)))
cat("Best model per criterion (ties: first listed):\n"); print(best, row.names = FALSE, digits = 4); w(best, "best_per_criterion.csv")

# ---- 7. FIGURES -------------------------------------------------------------------
tc <- which(colnames(X_tr) == "TotalCharges"); mc <- which(colnames(X_tr) == "MonthlyCharges"); te <- which(colnames(X_tr) == "tenure")
col <- rep("gray70", ncol(X_tr)); col[tc] <- "red"; col[mc] <- "darkorange"; col[te] <- "royalblue"; lwd <- rep(1, ncol(X_tr)); lwd[c(tc, mc, te)] <- 2.5
bstd <- as.matrix(fit_path$beta) * apply(X_tr, 2, sd)
png("figures/F1_lasso_path.png", 1500, 900, res = 150); par(mar = c(4.5, 4.5, 2, 1))
matplot(log(fit_path$lambda), t(bstd), type = "l", lty = 1, col = col, lwd = lwd, xlab = expression(log(lambda)), ylab = "Standardised coefficient")
abline(v = log(c(cv2$lambda.min, cv2$lambda.1se)), lty = 2, col = c("black", "darkgreen"), lwd = 1.5); abline(h = 0, col = "gray40")
legend("topright", bty = "n", cex = 0.8, lty = c(1, 1, 1, 2, 2), lwd = c(2.5, 2.5, 2.5, 1.5, 1.5), col = c("royalblue", "red", "darkorange", "black", "darkgreen"),
       legend = c("tenure", "TotalCharges", "MonthlyCharges", "lambda.min", "lambda.1se")); dev.off()
png("figures/F2_stage1_region.png", 1500, 900, res = 150); par(mar = c(4.5, 4.5, 2, 1))
plot(log(cv1$lambda), cv1$cvm, pch = 19, cex = 0.6, col = ifelse(cv1$cvm <= thr, "royalblue", "gray50"), ylim = range(c(cv1$cvm - cv1$cvsd, cv1$cvm + cv1$cvsd)),
     xlab = expression(log(lambda)), ylab = "5-fold CV binomial deviance")
segments(log(cv1$lambda), cv1$cvm - cv1$cvsd, log(cv1$lambda), cv1$cvm + cv1$cvsd, col = "gray80")
abline(h = thr, lty = 2, col = "red"); abline(v = log(range(fine)), lty = 3); abline(v = log(cv1$lambda.min), lty = 4)
legend("topleft", bty = "n", cex = 0.8, pch = c(19, 19, NA, NA, NA), lty = c(NA, NA, 2, 3, 4), col = c("royalblue", "gray50", "red", "black", "black"),
       legend = c("Within 1 SE of the minimum", "Outside", "One-SE threshold", "Stage-2 grid limits", "Broad lambda.min")); dev.off()
png("figures/F3_stage2_and_extended.png", 1600, 700, res = 150); par(mfrow = c(1, 2), mar = c(4.5, 4.5, 4, 1))
plot(cv2, main = ""); title("Stage 2: focused grid (50 values)", line = 2.6, cex.main = 0.95)
plot(cvx, main = ""); title("Check: grid extended to 1e-6 x lambda_max", line = 2.6, cex.main = 0.95); dev.off()
png("figures/F4_test_roc.png", 1000, 900, res = 150)
plot(rocs$GLM_full, lwd = 2, main = "Test-set ROC curves"); plot(rocs$Lasso_min, add = TRUE, col = "blue", lty = 2, lwd = 2); plot(rocs$Lasso_1se, add = TRUE, col = "red", lty = 3, lwd = 2)
legend("bottomright", bty = "n", lwd = 2, lty = 1:3, col = c("black", "blue", "red"),
       legend = sprintf("%s (AUC %.4f)", c("Ordinary GLM", "Lasso lambda.min", "Lasso lambda.1se"), sapply(rocs[c(1, 3, 4)], auc))); dev.off()
cat("\nDone. Tables in ./out, figures in ./figures.\n")
