# r_scripts/test_kegg.R
# Check of KEGG in go_enrichment.R, run inside the bioinformatics container:
#   docker compose cp bioinformatics_service/r_scripts/go_enrichment.R bioinformatics_service:/tmp/go_enrichment.R
#   docker compose cp bioinformatics_service/r_scripts/test_kegg.R    bioinformatics_service:/tmp/test_kegg.R
#   docker compose exec bioinformatics_service Rscript /tmp/test_kegg.R
# Uses 40 mouse cell-cycle genes, so the top KEGG pathway should be mmu04110 "Cell cycle".

source(Sys.getenv("GO_SCRIPT", "/tmp/go_enrichment.R"))
suppressPackageStartupMessages(library(org.Mm.eg.db))

cell_cycle <- c("Cdk1", "Ccnb1", "Ccnb2", "Ccna2", "Cdc20", "Bub1", "Bub1b", "Mad2l1", "Plk1", "Cdc25c",
                "Ccne1", "Cdk2", "Mcm2", "Mcm3", "Mcm4", "Mcm5", "Mcm6", "Mcm7", "Orc1", "Cdc6",
                "Pcna", "E2f1", "Rb1", "Cdkn1a", "Gadd45a", "Chek1", "Chek2", "Ttk", "Espl1", "Pttg1",
                "Smc1a", "Smc3", "Rad21", "Cdc45", "Cdc7", "Dbf4", "Cdc14b", "Ccnd1", "Cdk4", "Cdk6")
set.seed(1)
symbols <- keys(org.Mm.eg.db, keytype = "SYMBOL")
symbols <- symbols[!grepl("^(Gm|LOC|Rik)|Rik$", symbols)]
universe <- unique(c(cell_cycle, sample(symbols, 8000)))
scores <- setNames(rnorm(length(universe)), universe)
scores[cell_cycle] <- scores[cell_cycle] + 3          # cell-cycle genes at the top of the ranking

d <- file.path(tempdir(), "kegg_test"); dir.create(d, showWarnings = FALSE)
write.csv(data.frame(name = "test_list", gene = cell_cycle), file.path(d, "lists.csv"), row.names = FALSE)
write.csv(data.frame(name = "test_ranking", gene = names(scores), score = unname(scores), score_type = "std"),
          file.path(d, "rankings.csv"), row.names = FALSE)
write.csv(data.frame(gene = universe), file.path(d, "universe.csv"), row.names = FALSE)

t0 <- Sys.time()
n <- run_go_enrichment(file.path(d, "lists.csv"), file.path(d, "rankings.csv"), file.path(d, "universe.csv"),
                       file.path(d, "out"), "mmu", c("CC", "KEGG"), "BH", 0.05, 0.2, 10, 500, TRUE, 0.7)
cat(sprintf("\nFirst run: %.0f s\n", as.numeric(difftime(Sys.time(), t0, units = "secs"))))

terms <- read.csv(file.path(d, "out", "go_enrichment_results.csv"))
cat("\nSummary:\n"); print(read.csv(file.path(d, "out", "go_enrichment_summary.csv")))
k <- terms[terms$ontology == "KEGG", ]
k <- k[order(k$method, k$padj), ]
cat("\nTop KEGG terms:\n")
print(head(k[, c("method", "term_id", "description", "count", "padj", "nes")], 8), row.names = FALSE)
cat("\nGenes in the top ORA pathway:", k$genes[k$method == "ora"][1], "\n")

ok <- nrow(k) > 0 && any(k$term_id == "mmu04110") &&
      !any(grepl("Mus musculus", k$description)) &&
      grepl("Cdk1|Ccnb1|Plk1|Mcm", k$genes[k$method == "ora"][1])
t1 <- Sys.time()
invisible(.kegg_sets("mmu"))                          # second call should come from the cache
cat(sprintf("Cached KEGG lookup: %.2f s\n", as.numeric(difftime(Sys.time(), t1, units = "secs"))))
cat(if (ok) "\nKEGG TEST PASSED\n" else "\nKEGG TEST FAILED: see above\n")
