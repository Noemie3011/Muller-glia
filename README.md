import os
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc

# Filepaths
h5_file = "C:\\Users\\tb807\\Downloads\\GSM5208239_Control_filtered_feature_bc_matrix.h5"  # <-- Fill this in!
output_dir = os.path.join(os.path.dirname(h5_file), "Gene_Results")
umap_dir = os.path.join(output_dir, "UMAPs")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(umap_dir, exist_ok=True)

# Matrix Load
with h5py.File(h5_file, "r") as f:
    gene_names = [g.decode("utf-8") for g in f["matrix/features/name"][:]]
    barcodes = [b.decode("utf-8") for b in f["matrix/barcodes"][:]]
    data = f["matrix/data"][:]
    indices = f["matrix/indices"][:]
    indptr = f["matrix/indptr"][:]
    shape = f["matrix/shape"][:]

matrix = sp.csc_matrix((data, indices, indptr), shape=shape)

# AnnData: rows=cells, columns=genes
adata = sc.AnnData(X=matrix.T)
adata.var_names = pd.Index(gene_names).str.strip()
adata.obs_names = pd.Index(barcodes)

# Genes of interest 
gene_list = [
    "Lhx2", "Rho", "Crx", "Slc1a3", "Stx1a", "Stx1b", "Stx2", "Stx3", "Stx4", "Stx5",
    "Stx6", "Stx7", "Stx8", "Stx10", "Stx11", "Vamp1", "Vamp2", "Vamp3", "Vamp4", "Vamp5", "Vamp7",
    "Vamp8", "Vamp9", "Snap23", "Snap25", "Snap29", "Snap47", "Syt1", "Syt2", "Syt3", "Syt4", "Syt5",
    "Syt6", "Syt7", "Syt9", "Syt11", "Syt12", "Syt13", "Syt14", "Syt15", "Syt16", "Syt17", "Nsf",
    "Sec1", "Munc13", "Munc18", "Nrxn1", "Nrxn2", "Nrxn3", "Nlgn1", "Nlgn2", "Nlgn3", "Nlgn4",
    "Dlg4", "Shank1", "Shank2", "Shank3", "Bsn", "Pclo", "Syn1", "Syn2", "Syn3", "Psd95",
    "Gria1", "Gria2", "Gria3", "Gria4", "Gabra1", "Gabra2", "Gabra3", "Gabrb1", "Gabrb2", 
    "Gabrb3", "Gabrg2", "Gabrd", "Chrm2", "Chrm3"
]

# Quality control: to make sure Slc1a3 is present
if "Slc1a3" not in adata.var_names:
    raise ValueError("Slc1a3 not found in dataset. Check dataset!!")

# Mark Slc1a3+ cells
slc_expr = adata[:, "Slc1a3"].X
slc_expr = slc_expr.toarray().flatten() if sp.issparse(slc_expr) else np.array(slc_expr).flatten()
adata.obs["Slc1a3_positive"] = slc_expr > 0

# % of Slc1a3+ cells expressing each gene: makes a csv file with % of cells Slc1a3 expressing
results = {}
mask = adata.obs["Slc1a3_positive"].values

for gene in gene_list:
    if gene in adata.var_names:
        x = adata[:, gene].X
        x = x.toarray().flatten() if sp.issparse(x) else np.array(x).flatten()
        pct = (x[mask] > 0).mean() * 100 if mask.sum() > 0 else 0
        results[gene] = round(pct, 3)
    else:
        results[gene] = None  # gene not in data

df = pd.DataFrame.from_dict(results, orient="index", columns=["% Slc1a3+ Cells Expressing"])
df.index.name = "Gene"
df.sort_values(by="% Slc1a3+ Cells Expressing", ascending=False, inplace=True)
report_path = os.path.join(output_dir, "Slc1a3_Positive_Gene_Expression_Percentages.csv")
df.to_csv(report_path)
print(f"Slc1a3+ expression report saved to: {report_path}")

# Scanpy workflow
sc.settings.figdir = "figures"  # Default output for scanpy plots

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, min_mean=0.0125, max_mean=3, min_disp=0.5)

adata_hvg = adata[:, adata.var["highly_variable"]].copy()
sc.pp.scale(adata_hvg, max_value=10)
sc.tl.pca(adata_hvg, svd_solver="arpack")
sc.pp.neighbors(adata_hvg, n_neighbors=10, n_pcs=40)
sc.tl.umap(adata_hvg)
sc.tl.leiden(adata_hvg, resolution=0.1)

# Copy clustering/UMAP back to full data
adata.obsm["X_umap"] = adata_hvg.obsm["X_umap"]
adata.obs["leiden"] = adata_hvg.obs["leiden"]

# UMAP Cluster PNG: to make sure the clusters are the same as the reference paper 
sc.pl.umap(adata, color="leiden", save="_clusters.png", show=False)
src = os.path.join("figures", "umap_clusters.png")
dst = os.path.join(output_dir, "UMAP_Clusters.png")
if os.path.exists(src):
    os.replace(src, dst)
    print(f"Cluster UMAP saved to: {dst}")


# Reverse-style UMAPs for each gene (PNG, plasma_r colormap)
for gene in gene_list:
    if gene in adata.var_names:
        try:
            sc.pl.umap(
                adata,
                color=gene,
                cmap="plasma_r",  # yellow = low, purple = high
                save=f"_reverse_{gene}.png",
                show=False
            )
            fig_path = os.path.join("figures", f"umap_reverse_{gene}.png")
            out_path = os.path.join(umap_dir, f"Reverse_{gene}.png")
            if os.path.exists(fig_path):
                os.replace(fig_path, out_path)
                print(f"Reverse UMAP for {gene} saved to: {out_path}")
        except Exception as e:
            print(f"Error for {gene}: {e}")
    else:
        print(f"{gene} not found in dataset. Skipping reverse UMAP.")

