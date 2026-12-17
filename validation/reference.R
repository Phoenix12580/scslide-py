# Run from the checkout. Arguments: archived source, compatible Seurat clustering.R, output dir.
args <- commandArgs(TRUE)
root <- args[[1]]
out <- args[[3]]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
options(digits=17, warn=1)
suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
  library(pls)
  library(spls)
  library(future)
  library(future.apply)
  library(glmGamPoi)
})
for (f in list.files(file.path(root,"R"), pattern="[.]R$", full.names=TRUE)) source(f)
# Only the compatible Seurat branch exposes fixed WNN weights. Bind its two
# functions to a child environment without patching any installed package.
compat <- new.env(parent=asNamespace("Seurat"))
for (e in parse(args[[2]])) {
  if (is.call(e) && identical(e[[1]], as.name("<-")) &&
      as.character(e[[2]])[1] %in% c("FindModalityWeights","MultiModalNN","NNdist","PredictAssay"))
    eval(e,compat)
}
getFromNamespace <- function(x, ns, ...) {
  if (identical(ns,"Seurat") && exists(x,compat,inherits=FALSE)) return(compat[[x]])
  utils::getFromNamespace(x,ns,...)
}
put <- function(name, x) write.table(as.matrix(x),file.path(out,paste0(name,".tsv")),
    col.names=FALSE,row.names=FALSE,sep="\t",quote=FALSE)
report <- function(title, code) {
  only <- Sys.getenv("ONLY","")
  if (nzchar(only) && !title %in% strsplit(only,",")[[1]]) return(invisible(NULL))
  message("Start ", title)
  tryCatch({force(code);message("PASS ",title)},error=function(e){
    message("FAIL ",title,": ",conditionMessage(e))
    failed <<- c(failed,title)
  })
}
failed <- character()
set.seed(413)
n <- 384L
p <- 96L
s <- rep(1:24, each=16)
z <- sin(s*.33) + rnorm(n,sd=.5)
rna <- matrix(rpois(p*n,2), p, n)
rna[1:12,] <- rna[1:12,] + rep(round(2+exp(z)),each=12)
rownames(rna) <- paste0("g",1:p)
colnames(rna) <- paste0("c",1:n)
obj <- CreateSeuratObject(counts=as(rna,"dgCMatrix"))
obj$donor <- sprintf("s%02d",s)
obj$grp <- rep(c("A","B"),n/2)
obj$outcome <- sin(s*.33)
obj$condition <- rep(c("ctrl","case"),each=8,times=24)
obj$batch <- paste0("batch",rep(1:4,each=96))
obj <- NormalizeData(obj,verbose=FALSE)
VariableFeatures(obj) <- rownames(obj)[1:72]
obj <- ScaleData(obj,features=rownames(obj),verbose=FALSE)
pc <- matrix(rnorm(n*6),n,6,dimnames=list(colnames(obj),paste0("PC_",1:6)))
obj[['pca']] <- CreateDimReducObject(embeddings=pc,key="PC_",assay="RNA")
X <- as.matrix(LayerData(obj,layer="scale.data"))
Y <- cbind(obj$outcome,z)
ya <- matrix(rnorm(n*2),n,2)
put("counts",t(rna)); put("x",t(X)); put("pc",pc);put("y",Y);put("ya",ya)
put("chi",t(NormalizeChiSquared(rna,verbose=FALSE)))
report("pls", {
  for (nm in c("plsr","cppls","spls")) {
    fit <- RunPLS(X, Y=Y, Y.add=ya,ncomp=5,pls.function=nm,assay="RNA",
                  verbose=FALSE,save.model=nm!="spls")
    put(paste0(nm,"_scores"),Embeddings(fit))
    put(paste0(nm,"_genes"),rownames(Loadings(fit)))
    put(paste0(nm,"_proj"),Loadings(fit))
    if (nm!="spls") {
      pr <- PredictPLS(fit,t(X)[1:20,],ncomp=1:5)
      put(paste0(nm,"_pred"),matrix(pr,nrow=20))
      put(paste0(nm,"_coef"),matrix(fit@misc$model$coefficients,nrow=p))
      put(paste0(nm,"_xvar"),fit@stdev)
    }
  }
})
report("cor", {
  put("cor",QuickCorTest(obj,Y="outcome",group.by="grp",top.prop=.1,verbose=FALSE))
  put("cor2",QuickCorTest(obj,Y="batch",top.prop=.1,verbose=FALSE))
})
report("combat",{
  obj.dense <- obj
  LayerData(obj.dense,layer="data") <- as.matrix(LayerData(obj,layer="data"))
  for (par in c(TRUE,FALSE)) for (method in c("regression","subtraction")) {
    bc <- CorrectSampleComBat(obj.dense,batch_key="batch",condition_key="condition",
      control_label="ctrl",par.prior=par,method=method,correct.attenuation=method=="regression",
      floor.beta=if(method=="regression") .15 else NULL,verbose=FALSE)
    put(paste0("combat_",par,"_",method),t(as.matrix(LayerData(bc,layer="data"))))
  }
})
report("cellanova",{
  bc <- cellanova_calc_BE(obj,integrate_key="batch",control_dict=list(g=c("batch1","batch2","batch3")),
    reduction="pca",k_select=5,store.diagnostics=TRUE,verbose=FALSE)
  put("anova",t(as.matrix(LayerData(bc,assay="CORRECTED",layer="data"))))
})
report("diffusion",{
  M <- X[,1:48]
  for (metric in c("euclidean","cosine","rankcor","custom")) {
    d <- if(metric=="custom") as(Matrix(as.matrix(dist(t(M))),sparse=TRUE),"symmetricMatrix") else NULL
    fit <- RunDiffusionMap(M,assay="RNA",ncomp=5,metric=metric,distance.matrix=d,verbose=FALSE)
    put(paste0("dm_",metric),Embeddings(fit))
    put(paste0("eig_",metric),fit@stdev)
  }
})
report("sketch",{
  for (meth in c("Uniform","LeverageScore")) {
    o <- SketchDataByGroup(obj,group.by="donor",ncells=12,method=meth,verbose=FALSE)
    put(paste0("sketch_",meth),Cells(o[["sketch"]]))
    put(paste0("weight_",meth),o$leverage.score)
  }
})
report("single",{
  prep <- PrepareSampleObject(obj,group.by.Sketch="donor",ncells.per.group=12,ncells.landmark=64,
      Y="outcome",ncomp=5,k.nn=5,modality="single",verbose=FALSE)
  put("training",Cells(prep[["TRAINING"]]))
  put("landmarks",Cells(prep[["LANDMARK"]]))
  put("projection",Embeddings(prep[["proj.pls"]]))
  put("single",prep[["single.nn"]]@nn.idx)
  put("single_counts",t(GenerateSampleObject(prep,group.by="donor",return.seurat=FALSE)))
  saveRDS(prep,file.path(out,"prep.rds"))
})
if (!exists("prep") && file.exists(file.path(out,"prep.rds"))) prep <- readRDS(file.path(out,"prep.rds"))
report("exact",{
  exact <- FindsmNN(prep,sketch.assay="LANDMARK",reduction="proj.pls",k.nn=5,nn.method="rann",
                    nn.name="exact.nn",verbose=FALSE)
  put("exact",exact[["exact.nn"]]@nn.idx)
  put("exact_counts",t(GenerateSampleObject(exact,nn.name="exact.nn",group.by="donor",return.seurat=FALSE)))
})
for (nm in c("fixed","learned")) report(nm,{
  mm <- FindmmNN(prep,sketch.assay="LANDMARK",reduction.list=list("pca","proj.pls"),
    dims.list=list(1:6,1:5),k.nn=5,knn.range=52,fix.wnn.weights=if(nm=="fixed") c(.5,.5) else NULL,verbose=FALSE)
  put(nm,mm[["weighted.nn"]]@nn.idx)
  put(paste0(nm,"_dist"),mm[["weighted.nn"]]@nn.dist)
  so <- GenerateSampleObject(mm,nn.name="weighted.nn",group.by="donor",verbose=FALSE)
  put(paste0(nm,"_counts"),t(as.matrix(LayerData(so,layer="counts"))))
  put(paste0(nm,"_chi"),t(as.matrix(LayerData(so,layer="data"))))
  if(nm=="fixed") {
    lo <- BuildLandmarkObject(mm,so,features.to.test="outcome")
    put("lmcor",lo$cor.coef_outcome)
    put("lmumap",Embeddings(lo[["wnn.umap"]]))
    oo <- RunAndProjectUMAP(mm,nn.name="weighted.nn",k.nn=10,verbose=FALSE)
    put("umap",Embeddings(oo[["proj.sketched.umap"]]))
  }
})
report("trajectory",{
  set.seed(55)
  tr <- seq(-1,1,length.out=64)
  lat <- rnorm(64)
  counts <- matrix(rnbinom(96*64,mu=exp(3.6+outer(seq(-.9,.9,length.out=96),tr)+
                  rep(lat,each=96)*.25),size=12),96,64,
                  dimnames=list(paste0("g",1:96),paste0("s",1:64)))
  bulk <- NormalizeData(CreateSeuratObject(counts=as(counts,"dgCMatrix")),verbose=FALSE)
  bulk$tr <- tr
  bulk$lat <- lat
  put("bulk",t(counts));put("latent",cbind(tr,lat))
  de <- TrajDETest(bulk,traj.var="tr",latent.vars="lat",verbose=FALSE,complete.results=TRUE)
  write.table(de,file.path(out,"de.tsv"),quote=FALSE,sep="\t",row.names=FALSE)
})
report("exact_wnn",{
  # Only swap the search engine. scSLIDE, kernel weights and aggregation stay intact.
  compat$NNHelper <- function(data,query=data,k,method,...) {
    Seurat:::NNHelper(data=data,query=query,k=k,method="rann")
  }
  for (nm in c("fixed","learned")) {
    exact_mm <- FindmmNN(prep,sketch.assay="LANDMARK",reduction.list=list("pca","proj.pls"),
      dims.list=list(1:6,1:5),k.nn=5,knn.range=52,fix.wnn.weights=if(nm=="fixed") c(.5,.5) else NULL,verbose=FALSE)
    put(paste0(nm,"_exact_dist"),exact_mm[["weighted.nn"]]@nn.dist)
    put(paste0(nm,"_exact"),exact_mm[["weighted.nn"]]@nn.idx)
  }
})
report("pbmc_small",{
  data("pbmc_small",package="SeuratObject")
  pb <- pbmc_small
  px <- as.matrix(LayerData(pb,layer="data"))
  py <- model.matrix(~groups+0,pb[[]])
  put("pbmc",t(px)); put("pbmc_y",py)
  fit <- RunPLS(px, Y=py,ncomp=5,assay="RNA",verbose=FALSE,save.model=TRUE)
  put("pbmc_scores",Embeddings(fit))
  put("pbmc_pred",PredictPLS(fit,t(px)))
})
report("trajectory_large",{
  set.seed(125)
  tr <- seq(-1.5,1.5,length.out=48)
  batch <- rep(c("A","B","C"),16)
  g <- 500L
  eta <- outer(rnorm(g,2,.98),rep(1,48)) + outer(c(rnorm(100,0,.7),rep(0,400)),tr) +
    outer(rnorm(g,.1,.3),as.numeric(batch=="B"))
  counts <- matrix(rnbinom(g*48,mu=exp(eta),size=runif(g,3,25)),g,48,
                   dimnames=list(paste0("g",1:g),paste0("s",1:48)))
  bulk <- NormalizeData(CreateSeuratObject(counts=as(counts,"dgCMatrix")),verbose=FALSE)
  bulk$tr <- tr
  bulk$batch <- batch
  put("bulk_large",t(counts))
  put("tr_large",tr)
  de <- TrajDETest(bulk,traj.var="tr",latent.vars="batch",min.count=3,verbose=FALSE,complete.results=TRUE)
  write.table(de,file.path(out,"de_large.tsv"),quote=FALSE,sep="\t",row.names=FALSE)
})
capture.output(sessionInfo(),file=file.path(out,"session.txt"))
if(length(failed)) stop("Incomplete: ",paste(failed,collapse=", "))
