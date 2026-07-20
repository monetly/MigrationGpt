#!/usr/bin/env Rscript

# Build the frozen M8 Bald Eagle 2023/150 km tracking-free BirdFlow input.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop(
    paste(
      "Usage: preprocess_m8_bald_eagle_birdflow.R",
      "OUTPUT_DIR AMERICAS_CLIP_RDA AMERICAS_CRS_RDA"
    ),
    call. = FALSE
  )
}

output_dir <- normalizePath(args[[1]], mustWork = TRUE)
clip_path <- normalizePath(args[[2]], mustWork = TRUE)
crs_path <- normalizePath(args[[3]], mustWork = TRUE)

if (Sys.getenv("EBIRDST_DATA_DIR") == "") {
  stop("EBIRDST_DATA_DIR must point to the frozen eBird S&T cache", call. = FALSE)
}
if (as.character(utils::packageVersion("BirdFlowR")) != "0.1.0.9076") {
  stop("BirdFlowR 0.1.0.9076 is required", call. = FALSE)
}
if (as.character(utils::packageVersion("ebirdst")) != "3.2023.0") {
  stop("ebirdst 3.2023.0 is required", call. = FALSE)
}

clip_environment <- new.env(parent = emptyenv())
crs_environment <- new.env(parent = emptyenv())
load(clip_path, envir = clip_environment)
load(crs_path, envir = crs_environment)
if (!exists("americas_clip", envir = clip_environment, inherits = FALSE)) {
  stop("The clip RDA does not contain americas_clip", call. = FALSE)
}
if (!exists("americas_crs", envir = crs_environment, inherits = FALSE)) {
  stop("The CRS RDA does not contain americas_crs", call. = FALSE)
}

BirdFlowR::preprocess_species(
  species = "baleag",
  out_dir = output_dir,
  res = 150,
  clip = clip_environment$americas_clip,
  crs = crs_environment$americas_crs,
  trim_quantile = 0.99,
  overwrite = TRUE
)

output_path <- file.path(output_dir, "baleag_2023_150km.hdf5")
if (!file.exists(output_path)) {
  stop("BirdFlowR did not create the expected HDF5", call. = FALSE)
}
message("Saved ", output_path)
