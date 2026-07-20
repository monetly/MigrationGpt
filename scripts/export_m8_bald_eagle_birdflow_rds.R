#!/usr/bin/env Rscript

# Convert the validated M8 fitted HDF5 model to a BirdFlowR RDS interchange.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
  stop(
    "Usage: export_m8_bald_eagle_birdflow_rds.R INPUT_HDF5 OUTPUT_RDS",
    call. = FALSE
  )
}

input_path <- normalizePath(args[[1]], mustWork = TRUE)
output_path <- normalizePath(args[[2]], mustWork = FALSE)
output_dir <- dirname(output_path)
if (!dir.exists(output_dir)) {
  stop("Output directory does not exist: ", output_dir, call. = FALSE)
}
if (as.character(utils::packageVersion("BirdFlowR")) != "0.1.0.9076") {
  stop("BirdFlowR 0.1.0.9076 is required", call. = FALSE)
}

model <- BirdFlowR::import_birdflow(input_path)
if (as.character(model$species$species_code) != "baleag") {
  stop("Expected BirdFlow species_code=baleag", call. = FALSE)
}
if (as.character(model$species$scientific_name) != "Haliaeetus leucocephalus") {
  stop("Unexpected Bald Eagle scientific name", call. = FALSE)
}
if (as.integer(model$metadata$n_timesteps) != 52L) {
  stop("Expected exactly 52 BirdFlow timesteps", call. = FALSE)
}
if (!identical(dim(model$distr), c(896L, 52L))) {
  stop("Expected a 896 by 52 fitted distribution", call. = FALSE)
}
if (!identical(dim(model$geom$dynamic_mask), c(896L, 52L))) {
  stop("Expected a 896 by 52 dynamic mask", call. = FALSE)
}
if (length(model$marginals) < 52L) {
  stop("Expected all 52 fitted weekly transition marginals", call. = FALSE)
}

saveRDS(model, output_path, version = 3)
message("Saved ", output_path)
