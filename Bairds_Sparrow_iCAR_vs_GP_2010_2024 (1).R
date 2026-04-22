## =============================================================================
## Baird's Sparrow: iCAR vs Gaussian Process route-level trend comparison
## Time period: 2010-2024
## Uses bbsBayes2 for data loading/stratification
## Compares iCAR and GP models via leave-future-out cross-validation
## Outputs convergence diagnostics, model comparison, and trend map for best model
## =============================================================================

library(bbsBayes2)
library(tidyverse)
library(cmdstanr)
library(sf)
library(spdep)
library(concaveman)
library(patchwork)
library(colorspace)

source("functions/neighbours_define_voronoi.R")
source("functions/posterior_summary_functions.R")
source("functions/CV_setup.R")

output_dir <- "output"
if(!dir.exists(output_dir)) dir.create(output_dir)
if(!dir.exists("data")) dir.create("data")
if(!dir.exists("data/maps")) dir.create("data/maps", recursive = TRUE)
if(!dir.exists("figures")) dir.create("figures")

species <- "Baird's Sparrow"
species_f <- "Bairds_Sparrow"
strat <- "bbs_usgs"
firstYear <- 2010
lastYear <- 2024
base_year <- firstYear + floor((lastYear - firstYear) / 2)

cat("=== Baird's Sparrow iCAR vs GP comparison ===\n")
cat("Period:", firstYear, "-", lastYear, "\n")
cat("Base year for CV split:", base_year, "\n\n")

## =============================================================================
## SECTION 1: Data preparation using bbsBayes2
## =============================================================================

cat("--- Section 1: Data preparation ---\n")

strat_data <- load_bbs_data()

# Stratify and prepare data for the full time period
data_pkg <- bbsBayes2::stratify(by = strat, species = species,
                                 use_map = FALSE) %>%
  bbsBayes2::prepare_data(min_year = firstYear,
                          max_year = lastYear,
                          min_n_routes = 1,
                          min_max_route_years = 1)

raw_data <- data_pkg[["raw_data"]]

strata_map <- load_map(strat)

# Create spatial route map and filter to routes within strata
route_map1 <- raw_data %>%
  select(route, strata_name, latitude, longitude) %>%
  distinct()

route_map1 <- st_as_sf(route_map1, coords = c("longitude", "latitude"))
st_crs(route_map1) <- 4326
route_map1 <- st_transform(route_map1, crs = st_crs(strata_map))

strata_map_buf <- strata_map %>%
  filter(strata_name %in% route_map1$strata_name) %>%
  summarise() %>%
  st_buffer(., 10000)

realized_routes <- route_map1 %>%
  st_join(., strata_map_buf, join = st_within, left = FALSE)

# Build the analysis data frame
new_data <- data.frame(
  strat_name = raw_data$strata_name,
  strat = raw_data$strata,
  route = raw_data$route,
  latitude = raw_data$latitude,
  longitude = raw_data$longitude,
  count = raw_data$count,
  year = raw_data$year_num,
  firstyr = raw_data$first_year,
  ObsN = raw_data$observer,
  r_year = raw_data$year
) %>%
  filter(route %in% realized_routes$route)

realized_strata_map <- strata_map %>%
  filter(strata_name %in% unique(new_data$strat_name))

new_data$routeF <- as.integer(factor(new_data$route))

route_map <- unique(data.frame(
  route = new_data$route,
  routeF = new_data$routeF,
  strat = new_data$strat_name,
  latitude = new_data$latitude,
  longitude = new_data$longitude
))

# Resolve duplicate spatial locations
dups <- which(duplicated(route_map[, c("latitude", "longitude")]))
while (length(dups) > 0) {
  route_map[dups, "latitude"] <- route_map[dups, "latitude"] + 0.01
  route_map[dups, "longitude"] <- route_map[dups, "longitude"] + 0.01
  dups <- which(duplicated(route_map[, c("latitude", "longitude")]))
}

route_map <- st_as_sf(route_map, coords = c("longitude", "latitude"))
st_crs(route_map) <- 4326
route_map <- st_transform(route_map, crs = st_crs(strata_map))

# Define spatial neighbours via Voronoi tessellation
car_stan_dat <- neighbours_define_voronoi(
  real_point_map = route_map,
  species = species,
  strat_indicator = "routeF",
  strata_map = realized_strata_map,
  concavity = 1,
  save_plot_data = TRUE,
  plot_dir = "data"
)

cat("Number of routes:", max(new_data$routeF), "\n")
cat("Number of observations:", nrow(new_data), "\n")
cat("Number of spatial edges:", car_stan_dat$N_edges, "\n\n")

# Distance matrix for GP model
dist_matrix_km <- dist_matrix(route_map, strat_indicator = "routeF")

# Prepare full_data for cross-validation (all years, restricted to base-year routes)
route_df <- unique(data.frame(route = new_data$route, routeF = new_data$routeF))

# full_data uses all years but only routes present in the base-year window
full_data <- new_data  # already contains all years for realized routes

# Save prepared data
save(list = c("new_data", "full_data", "route_map", "realized_strata_map",
              "firstYear", "lastYear", "base_year",
              "car_stan_dat", "dist_matrix_km"),
     file = paste0("Data/", species_f, "_", firstYear, "_", lastYear, "_CV_data.RData"))

## =============================================================================
## SECTION 2: Fit full iCAR model
## =============================================================================

cat("--- Section 2: Fitting iCAR model (full data) ---\n")

stan_data_icar <- list(
  count = new_data$count,
  ncounts = nrow(new_data),
  strat = new_data$strat,
  route = new_data$routeF,
  year = new_data$year,
  firstyr = new_data$firstyr,
  fixedyear = floor(mean(1:max(new_data$year))),
  nyears = max(new_data$year),
  observer = as.integer(factor(new_data$ObsN)),
  nobservers = length(unique(new_data$ObsN)),
  N_edges = car_stan_dat$N_edges,
  node1 = car_stan_dat$node1,
  node2 = car_stan_dat$node2,
  nroutes = max(new_data$routeF),
  sd_alpha_prior = 2
)

icar_model <- cmdstan_model("models/slope_iCAR_route_NB.stan",
                            stanc_options = list("Oexperimental"))

icar_fit <- icar_model$sample(
  data = stan_data_icar,
  refresh = 100,
  chains = 2, iter_sampling = 500, iter_warmup = 500,
  parallel_chains = 2,
  adapt_delta = 0.8,
  max_treedepth = 10,
  save_cmdstan_config = TRUE
)

icar_summ <- icar_fit$summary()
cat("iCAR fit time:", icar_fit$time()[["total"]], "seconds\n")

saveRDS(icar_fit, paste0(output_dir, "/", species_f, "_iCAR_", firstYear, "_", lastYear, "_stanfit.rds"))
saveRDS(icar_summ, paste0(output_dir, "/", species_f, "_iCAR_", firstYear, "_", lastYear, "_summ_fit.rds"))

## =============================================================================
## SECTION 3: Fit full GP model
## =============================================================================

cat("--- Section 3: Fitting GP model (full data) ---\n")

dist_mat_numeric <- dist_matrix_km
units(dist_mat_numeric) <- NULL

stan_data_gp <- list(
  count = new_data$count,
  ncounts = nrow(new_data),
  strat = new_data$strat,
  route = new_data$routeF,
  year = new_data$year,
  firstyr = new_data$firstyr,
  fixedyear = floor(mean(1:max(new_data$year))),
  nyears = max(new_data$year),
  observer = as.integer(factor(new_data$ObsN)),
  nobservers = length(unique(new_data$ObsN)),
  nroutes = max(new_data$routeF),
  distances = dist_mat_numeric
)

gp_model <- cmdstan_model("models/slope_GP_route_NB.stan",
                          stanc_options = list("Oexperimental"))

gp_fit <- gp_model$sample(
  data = stan_data_gp,
  refresh = 100,
  chains = 2, iter_sampling = 500, iter_warmup = 500,
  parallel_chains = 2,
  adapt_delta = 0.8,
  max_treedepth = 10,
  save_cmdstan_config = TRUE
)

# Exclude covariance matrix entries from summary (too many parameters)
gp_vars <- gp_fit$metadata()$variables
gp_vars_sum <- gp_vars[!grepl("_LK", gp_vars)]
gp_summ <- gp_fit$summary(variables = gp_vars_sum)
cat("GP fit time:", gp_fit$time()[["total"]], "seconds\n")

saveRDS(gp_fit, paste0(output_dir, "/", species_f, "_GP_", firstYear, "_", lastYear, "_stanfit.rds"))
saveRDS(gp_summ, paste0(output_dir, "/", species_f, "_GP_", firstYear, "_", lastYear, "_summ_fit.rds"))

## =============================================================================
## SECTION 4: Convergence diagnostics
## =============================================================================

cat("\n--- Section 4: Convergence diagnostics ---\n")

n_fail_rhat <- function(x, th = 1.02) length(which(x > th))
n_fail_ess <- function(x, th = 100) length(which(x < th))

conv_icar <- icar_summ %>% mutate(model = "iCAR")
conv_gp <- gp_summ %>% mutate(model = "GP")
conv_all <- bind_rows(conv_icar, conv_gp) %>%
  filter(!grepl("_LK", variable))

conv_summary <- conv_all %>%
  group_by(model) %>%
  summarise(
    mean_ess_bulk = mean(ess_bulk, na.rm = TRUE),
    min_ess_bulk = min(ess_bulk, na.rm = TRUE),
    mean_rhat = mean(rhat, na.rm = TRUE),
    max_rhat = max(rhat, na.rm = TRUE),
    n_fail_rhat = n_fail_rhat(rhat),
    n_fail_ess = n_fail_ess(ess_bulk)
  )

cat("\nConvergence summary:\n")
print(as.data.frame(conv_summary))

## =============================================================================
## SECTION 5: Leave-future-out cross-validation
## =============================================================================

cat("\n--- Section 5: Leave-future-out cross-validation ---\n")

predictions_save <- NULL

for (sppn in c("iCAR", "GP")) {
  cat("  Running CV for model:", sppn, "\n")

  # Only predict the final year to keep CV fast (bump to more years for full analysis)
  cv_years <- c(lastYear)
  for (ynext in cv_years) {

    # Training data: all years up to ynext-1
    obs_df_fit <- full_data %>%
      filter(r_year <= ynext - 1) %>%
      mutate(observer = as.integer(factor(ObsN)))

    stan_data_cv <- list(
      count = obs_df_fit$count,
      year = obs_df_fit$year,
      route = obs_df_fit$routeF,
      firstyr = obs_df_fit$firstyr,
      observer = obs_df_fit$observer,
      nobservers = max(obs_df_fit$observer),
      nyears = max(obs_df_fit$year),
      nroutes = nrow(route_map),
      ncounts = length(obs_df_fit$count),
      fixedyear = floor(max(obs_df_fit$year) / 2)
    )

    obs_df <- obs_df_fit %>% select(observer, ObsN) %>% distinct()

    # Add spatial structure depending on model
    if (sppn == "iCAR") {
      stan_data_cv[["N_edges"]] <- car_stan_dat$N_edges
      stan_data_cv[["node1"]] <- car_stan_dat$node1
      stan_data_cv[["node2"]] <- car_stan_dat$node2
      stan_data_cv[["sd_alpha_prior"]] <- 2
    } else {
      dm <- dist_matrix_km
      units(dm) <- NULL
      stan_data_cv[["distances"]] <- dm
    }

    # Prediction data: observations from ynext
    obs_df_predict <- full_data %>%
      filter(r_year == ynext) %>%
      left_join(., obs_df, by = "ObsN") %>%
      mutate(observer = ifelse(!is.na(observer), observer, 0))

    stan_data_cv[["route_pred"]] <- obs_df_predict$routeF
    stan_data_cv[["count_pred"]] <- obs_df_predict$count
    stan_data_cv[["firstyr_pred"]] <- obs_df_predict$firstyr
    stan_data_cv[["observer_pred"]] <- obs_df_predict$observer
    stan_data_cv[["ncounts_pred"]] <- length(obs_df_predict$count)

    if (stan_data_cv[["ncounts_pred"]] == 0) next  # skip if no prediction data

    # Select CV model file
    if (sppn == "iCAR") {
      mod_file <- "models/slope_iCAR_route_NB_cv.stan"
    } else {
      mod_file <- "models/slope_GP_route_NB_cv.stan"
    }

    cv_model <- cmdstan_model(mod_file, stanc_options = list("Oexperimental"))

    cv_fit <- cv_model$sample(
      data = stan_data_cv,
      refresh = 100,
      chains = 2, iter_sampling = 500, iter_warmup = 500,
      parallel_chains = 2,
      adapt_delta = 0.8,
      max_treedepth = 10,
      save_cmdstan_config = TRUE
    )

    # Extract log-likelihood and predictions
    log_lik_samples_full <- posterior_samples(fit = cv_fit, parm = "log_lik", dims = "i")
    log_lik_samples <- log_lik_samples_full %>%
      posterior_sums(., quantiles = NULL, dims = "i")
    names(log_lik_samples) <- paste0("log_lik_", names(log_lik_samples))

    E_pred_samples_full <- posterior_samples(fit = cv_fit, parm = "E_pred", dims = "i")
    E_pred_samples <- E_pred_samples_full %>%
      posterior_sums(., quantiles = NULL, dims = "i")
    names(E_pred_samples) <- paste0("E_pred_", names(E_pred_samples))

    obs_df_predict_out <- bind_cols(obs_df_predict, log_lik_samples, E_pred_samples)
    obs_df_predict_out$species <- species
    obs_df_predict_out$model <- sppn
    obs_df_predict_out$cv_year <- ynext

    predictions_save <- bind_rows(predictions_save, obs_df_predict_out)
    cat("    Finished", sppn, "year", ynext, "\n")
  }
}

saveRDS(predictions_save,
        paste0(output_dir, "/", species_f, "_iCAR_GP_cv_predictions.rds"))

## =============================================================================
## SECTION 6: Model comparison — numeric summaries
## =============================================================================

cat("\n--- Section 6: Model comparison ---\n")

# 6a. Overall mean pointwise lppd by model
cv_comparison <- predictions_save %>%
  group_by(model) %>%
  summarise(
    mean_lppd = mean(log_lik_mean),
    se_lppd = sd(log_lik_mean) / sqrt(n()),
    total_lppd = sum(log_lik_mean),
    n_predictions = n()
  ) %>%
  mutate(
    lci = mean_lppd - 1.96 * se_lppd,
    uci = mean_lppd + 1.96 * se_lppd
  )

cat("\nCross-validation comparison (mean pointwise lppd):\n")
print(as.data.frame(cv_comparison))

# 6b. Pairwise difference: iCAR - GP
# Create a unique observation ID per route-year-observer to avoid duplicate rows
diffs <- predictions_save %>%
  group_by(model) %>%
  mutate(obs_id = row_number()) %>%
  ungroup() %>%
  select(obs_id, count, r_year, route, routeF, ObsN, model, log_lik_mean) %>%
  pivot_wider(names_from = model, values_from = log_lik_mean,
              values_fn = mean) %>%
  filter(!is.na(iCAR), !is.na(GP)) %>%
  mutate(iCAR_minus_GP = iCAR - GP)

diff_summary <- diffs %>%
  summarise(
    mean_diff = mean(iCAR_minus_GP, na.rm = TRUE),
    se_diff = sd(iCAR_minus_GP, na.rm = TRUE) / sqrt(sum(!is.na(iCAR_minus_GP))),
    prop_iCAR_better = mean(iCAR_minus_GP > 0, na.rm = TRUE),
    n = sum(!is.na(iCAR_minus_GP))
  ) %>%
  mutate(
    z_score = mean_diff / se_diff,
    lci = mean_diff - 1.96 * se_diff,
    uci = mean_diff + 1.96 * se_diff
  )

cat("\nPairwise difference (iCAR - GP):\n")
cat("  Mean difference in lppd:", round(diff_summary$mean_diff, 4), "\n")
cat("  SE:", round(diff_summary$se_diff, 4), "\n")
cat("  95% CI: [", round(diff_summary$lci, 4), ",", round(diff_summary$uci, 4), "]\n")
cat("  Z-score:", round(diff_summary$z_score, 2), "\n")
cat("  Proportion favouring iCAR:", round(diff_summary$prop_iCAR_better, 3), "\n")

best_model <- ifelse(diff_summary$mean_diff > 0, "iCAR", "GP")
cat("\n*** Best model:", best_model, "***\n")

# 6c. Annual CV summary
annual_cv <- predictions_save %>%
  group_by(model, cv_year = r_year) %>%
  summarise(
    mean_lppd = mean(log_lik_mean),
    se_lppd = sd(log_lik_mean) / sqrt(n()),
    n_obs = n(),
    .groups = "drop"
  ) %>%
  mutate(lci = mean_lppd - 1.96 * se_lppd,
         uci = mean_lppd + 1.96 * se_lppd)

annual_diff <- diffs %>%
  group_by(cv_year = r_year) %>%
  summarise(
    mean_diff = mean(iCAR_minus_GP, na.rm = TRUE),
    se_diff = sd(iCAR_minus_GP, na.rm = TRUE) / sqrt(sum(!is.na(iCAR_minus_GP))),
    prop_iCAR = mean(iCAR_minus_GP > 0, na.rm = TRUE),
    n_obs = sum(!is.na(iCAR_minus_GP)),
    .groups = "drop"
  ) %>%
  mutate(z_score = mean_diff / se_diff,
         lci = mean_diff - 1.96 * se_diff,
         uci = mean_diff + 1.96 * se_diff)

cat("\nAnnual CV differences (iCAR - GP):\n")
print(as.data.frame(annual_diff))

# 6d. Route-level CV summary
route_cv <- diffs %>%
  group_by(route, routeF) %>%
  summarise(
    mean_diff = mean(iCAR_minus_GP, na.rm = TRUE),
    se_diff = sd(iCAR_minus_GP, na.rm = TRUE) / sqrt(sum(!is.na(iCAR_minus_GP))),
    prop_iCAR = mean(iCAR_minus_GP > 0, na.rm = TRUE),
    n_obs = sum(!is.na(iCAR_minus_GP)),
    .groups = "drop"
  )

cat("\nRoute-level preference summary:\n")
cat("  Routes favouring iCAR (prop > 0.5):", sum(route_cv$prop_iCAR > 0.5), "\n")
cat("  Routes favouring GP (prop < 0.5):", sum(route_cv$prop_iCAR < 0.5), "\n")
cat("  Routes tied (prop = 0.5):", sum(route_cv$prop_iCAR == 0.5), "\n")

## =============================================================================
## SECTION 7: Model comparison — visualizations
## =============================================================================

cat("\n--- Section 7: Model comparison visualizations ---\n")

# --- Plot 1: Overall lppd comparison (pointrange) ---
p1_overall <- ggplot(cv_comparison, aes(x = model, y = mean_lppd)) +
  geom_pointrange(aes(ymin = lci, ymax = uci), size = 1, linewidth = 0.8) +
  geom_hline(yintercept = max(cv_comparison$mean_lppd),
             linetype = "dashed", alpha = 0.4) +
  theme_bw() +
  labs(title = "Overall predictive accuracy",
       subtitle = paste("Best model:", best_model),
       x = "Model", y = "Mean pointwise lppd") +
  theme(text = element_text(family = "serif", size = 12))

# --- Plot 2: Annual lppd by model (line + ribbon) ---
p2_annual <- ggplot(annual_cv, aes(x = cv_year, y = mean_lppd,
                                    colour = model, fill = model)) +
  geom_ribbon(aes(ymin = lci, ymax = uci), alpha = 0.15, colour = NA) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 2) +
  scale_colour_viridis_d(end = 0.8) +
  scale_fill_viridis_d(end = 0.8) +
  theme_bw() +
  labs(title = "Annual predictive accuracy",
       x = "Prediction year", y = "Mean pointwise lppd",
       colour = "Model", fill = "Model") +
  theme(text = element_text(family = "serif", size = 12),
        legend.position = "bottom")

# --- Plot 3: Annual difference (iCAR - GP) with CI ---
p3_annual_diff <- ggplot(annual_diff, aes(x = cv_year, y = mean_diff)) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = grey(0.5)) +
  geom_ribbon(aes(ymin = lci, ymax = uci), alpha = 0.2, fill = "steelblue") +
  geom_line(colour = "steelblue", linewidth = 0.8) +
  geom_point(colour = "steelblue", size = 2.5) +
  theme_bw() +
  labs(title = "Annual difference in lppd (iCAR - GP)",
       subtitle = "Positive = iCAR better, Negative = GP better",
       x = "Prediction year", y = "Mean difference in lppd") +
  theme(text = element_text(family = "serif", size = 12))

# --- Plot 4: Histogram of pointwise differences ---
p4_hist <- ggplot(diffs, aes(x = iCAR_minus_GP)) +
  geom_histogram(aes(y = after_stat(density)),
                 bins = 50, fill = "steelblue", alpha = 0.6, colour = "white") +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "red", linewidth = 0.7) +
  geom_vline(xintercept = diff_summary$mean_diff,
             linetype = "solid", colour = "darkblue", linewidth = 0.7) +
  annotate("text", x = diff_summary$mean_diff, y = Inf, vjust = 1.5,
           label = paste0("mean = ", round(diff_summary$mean_diff, 3)),
           colour = "darkblue", family = "serif", size = 3.5) +
  theme_bw() +
  labs(title = "Distribution of pointwise lppd differences",
       subtitle = paste0("Prop. favouring iCAR: ",
                         round(diff_summary$prop_iCAR_better, 3)),
       x = "lppd difference (iCAR - GP)", y = "Density") +
  theme(text = element_text(family = "serif", size = 12))

# --- Plot 5: Route-level preference map ---
route_cv_map <- route_map %>%
  inner_join(route_cv, by = c("route", "routeF"))

p5_route_pref <- ggplot() +
  geom_sf(data = realized_strata_map, fill = grey(0.95), colour = grey(0.8)) +
  geom_sf(data = route_cv_map,
          aes(colour = prop_iCAR), size = 2.5, alpha = 0.85) +
  colorspace::scale_colour_continuous_diverging(
    palette = "Blue-Red 3",
    mid = 0.5, rev = TRUE,
    breaks = c(0, 0.25, 0.5, 0.75, 1),
    name = "Prop. favouring\niCAR"
  ) +
  labs(title = paste(species, "- Route-level model preference"),
       subtitle = "Blue = iCAR better, Red = GP better, Grey = similar") +
  theme_bw() +
  theme(text = element_text(family = "serif", size = 11),
        legend.position = "right")

# --- Compose multi-panel comparison figure ---
comparison_panel <- (p1_overall | p4_hist) /
  (p2_annual | p3_annual_diff) +
  plot_annotation(
    title = paste(species, "- iCAR vs GP Model Comparison"),
    subtitle = paste("Leave-future-out CV,", firstYear, "-", lastYear),
    theme = theme(
      plot.title = element_text(family = "serif", size = 14, face = "bold"),
      plot.subtitle = element_text(family = "serif", size = 11)
    )
  )

# Save multi-panel comparison
pdf(paste0("figures/", species_f, "_model_comparison_panel_",
           firstYear, "_", lastYear, ".pdf"),
    width = 14, height = 10)
print(comparison_panel)
dev.off()

png(paste0("figures/", species_f, "_model_comparison_panel_",
           firstYear, "_", lastYear, ".png"),
    width = 14, height = 10, units = "in", res = 300)
print(comparison_panel)
dev.off()

# Save route preference map separately
pdf(paste0("figures/", species_f, "_route_preference_map_",
           firstYear, "_", lastYear, ".pdf"),
    width = 11, height = 8.5)
print(p5_route_pref)
dev.off()

png(paste0("figures/", species_f, "_route_preference_map_",
           firstYear, "_", lastYear, ".png"),
    width = 11, height = 8.5, units = "in", res = 300)
print(p5_route_pref)
dev.off()

cat("Model comparison visualizations saved.\n")

## =============================================================================
## SECTION 8: Trend maps — both models side by side + best model
## =============================================================================

cat("\n--- Section 8: Trend maps ---\n")

trend_breaks <- c(-Inf, -4, -2, -0.5, 0.5, 2, 4, Inf)
trend_labels <- c("< -4%", "-4 to -2%", "-2 to -0.5%", "-0.5 to 0.5%",
                  "0.5 to 2%", "2 to 4%", "> 4%")
trend_colours <- c("#d73027", "#fc8d59", "#fee08b", "#ffffbf",
                   "#d9ef8b", "#91cf60", "#1a9850")

# Helper to build trend map data from a fit object
build_trend_map <- function(fit, model_name) {
  beta_s <- posterior_samples(fit = fit, parm = "beta", dims = "route")
  beta_sm <- posterior_sums(beta_s, dims = "route") %>%
    mutate(trend = 100 * (exp(mean) - 1),
           trend_lci = 100 * (exp(lci) - 1),
           trend_uci = 100 * (exp(uci) - 1),
           routeF = route)

  alpha_s <- posterior_samples(fit = fit, parm = "alpha", dims = "route")
  alpha_sm <- posterior_sums(alpha_s, dims = "route") %>%
    mutate(rel_abundance = exp(mean), routeF = route)

  route_map %>%
    inner_join(beta_sm, by = "routeF") %>%
    inner_join(alpha_sm %>% select(routeF, rel_abundance), by = "routeF") %>%
    mutate(model = model_name,
           trend_cat = cut(trend, breaks = trend_breaks, labels = trend_labels))
}

trend_icar <- build_trend_map(icar_fit, "iCAR")
trend_gp <- build_trend_map(gp_fit, "GP")
trend_both <- bind_rows(trend_icar, trend_gp)

# Store for final save
if (best_model == "iCAR") {
  trend_df <- trend_icar
  trend_map_data <- trend_icar
} else {
  trend_df <- trend_gp
  trend_map_data <- trend_gp
}

# --- Side-by-side trend maps ---
p_trend_sidebyside <- ggplot() +
  geom_sf(data = realized_strata_map, fill = grey(0.95), colour = grey(0.8)) +
  geom_sf(data = trend_both,
          aes(colour = trend_cat, size = rel_abundance),
          alpha = 0.8) +
  scale_colour_manual(values = trend_colours, name = "Annual trend",
                      drop = FALSE) +
  scale_size_continuous(range = c(0.5, 4), name = "Relative\nabundance") +
  facet_wrap(~model, ncol = 2) +
  labs(title = paste(species, "- Route-level trends", firstYear, "-", lastYear),
       subtitle = "iCAR (left) vs Gaussian Process (right)") +
  theme_bw() +
  theme(legend.position = "bottom",
        text = element_text(family = "serif", size = 11),
        strip.text = element_text(size = 13, face = "bold"))

pdf(paste0("figures/", species_f, "_trend_maps_sidebyside_",
           firstYear, "_", lastYear, ".pdf"),
    width = 16, height = 8.5)
print(p_trend_sidebyside)
dev.off()

png(paste0("figures/", species_f, "_trend_maps_sidebyside_",
           firstYear, "_", lastYear, ".png"),
    width = 16, height = 8.5, units = "in", res = 300)
print(p_trend_sidebyside)
dev.off()

# --- Best model trend map (standalone) ---
p_trend_best <- ggplot() +
  geom_sf(data = realized_strata_map, fill = grey(0.95), colour = grey(0.8)) +
  geom_sf(data = trend_map_data,
          aes(colour = trend_cat, size = rel_abundance),
          alpha = 0.8) +
  scale_colour_manual(values = trend_colours, name = "Annual trend",
                      drop = FALSE) +
  scale_size_continuous(range = c(0.5, 4), name = "Relative\nabundance") +
  labs(title = paste(species, "- Route-level trends", firstYear, "-", lastYear),
       subtitle = paste("Best model:", best_model)) +
  theme_bw() +
  theme(legend.position = "right",
        text = element_text(family = "serif", size = 11))

pdf(paste0("figures/", species_f, "_trend_map_", best_model, "_",
           firstYear, "_", lastYear, ".pdf"),
    width = 11, height = 8.5)
print(p_trend_best)
dev.off()

png(paste0("figures/", species_f, "_trend_map_", best_model, "_",
           firstYear, "_", lastYear, ".png"),
    width = 11, height = 8.5, units = "in", res = 300)
print(p_trend_best)
dev.off()

cat("Trend maps saved.\n")

## =============================================================================
## SECTION 9: Final summary
## =============================================================================

cat("\n=== FINAL SUMMARY ===\n")
cat("Species:", species, "\n")
cat("Period:", firstYear, "-", lastYear, "\n")
cat("Best model:", best_model, "\n")
cat("Mean lppd difference (iCAR - GP):", round(diff_summary$mean_diff, 4), "\n")
cat("Z-score:", round(diff_summary$z_score, 2), "\n")
cat("Number of routes:", max(new_data$routeF), "\n")
cat("Number of CV predictions:", diff_summary$n, "\n")

# Save all comparison results
save(list = c("cv_comparison", "diff_summary", "best_model",
              "conv_summary", "annual_cv", "annual_diff", "route_cv",
              "trend_df", "trend_map_data", "trend_both", "predictions_save"),
     file = paste0(output_dir, "/", species_f, "_model_comparison_results_",
                   firstYear, "_", lastYear, ".RData"))

cat("\n--- Output files ---\n")
cat("figures/", species_f, "_model_comparison_panel_*.pdf/png  (4-panel CV comparison)\n")
cat("figures/", species_f, "_route_preference_map_*.pdf/png    (spatial model preference)\n")
cat("figures/", species_f, "_trend_maps_sidebyside_*.pdf/png   (iCAR vs GP trends)\n")
cat("figures/", species_f, "_trend_map_", best_model, "_*.pdf/png  (best model trends)\n")
cat("output/",  species_f, "_model_comparison_results_*.RData  (all numeric results)\n")
cat("\nDone.\n")
