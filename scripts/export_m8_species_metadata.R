#!/usr/bin/env Rscript

# Export the exact eBird and BirdFlow species metadata used by M8 screening.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
  stop(
    paste(
      "Usage: export_m8_species_metadata.R",
      "BIRDFLOW_COLLECTION_INDEX_RDS OUTPUT_DIR"
    ),
    call. = FALSE
  )
}

birdflow_index_path <- normalizePath(args[[1]], mustWork = TRUE)
output_dir <- normalizePath(args[[2]], mustWork = FALSE)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

expected_ebirdst_version <- "3.2023.0"
actual_ebirdst_version <- as.character(utils::packageVersion("ebirdst"))
if (actual_ebirdst_version != expected_ebirdst_version) {
  stop(
    paste(
      "ebirdst", expected_ebirdst_version, "is required; found",
      actual_ebirdst_version
    ),
    call. = FALSE
  )
}

ebird_columns <- c(
  "species_code",
  "scientific_name",
  "common_name",
  "is_resident",
  "breeding_quality",
  "nonbreeding_quality",
  "postbreeding_migration_quality",
  "prebreeding_migration_quality",
  "status_version_year"
)
ebird_runs <- ebirdst::ebirdst_runs[, ebird_columns]
if (nrow(ebird_runs) != 2981) {
  stop("Expected 2,981 eBird 2023 Status species", call. = FALSE)
}

birdflow_index <- readRDS(birdflow_index_path)
birdflow_columns <- c("species_code", "scientific_name", "common_name")
missing_columns <- setdiff(birdflow_columns, names(birdflow_index))
if (length(missing_columns) > 0) {
  stop(
    paste("BirdFlow index is missing:", paste(missing_columns, collapse = ", ")),
    call. = FALSE
  )
}

utils::write.table(
  ebird_runs,
  file.path(output_dir, "ebirdst_2023_runs.tsv"),
  row.names = FALSE,
  sep = "\t",
  quote = FALSE,
  na = ""
)
utils::write.table(
  birdflow_index[, birdflow_columns],
  file.path(output_dir, "birdflow_2026_species.tsv"),
  row.names = FALSE,
  sep = "\t",
  quote = FALSE,
  na = ""
)

message("Exported eBird and BirdFlow species metadata to ", output_dir)
