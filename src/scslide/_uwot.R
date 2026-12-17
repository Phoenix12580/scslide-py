arg <- commandArgs(TRUE)
idx <- as.matrix(read.table("indices"))
d <- as.matrix(read.table("dist"))
i <- scan("rows",quiet=TRUE)
project <- as.integer(arg[3])==1L
set.seed(as.integer(arg[1]))
model <- uwot::umap(X=NULL,nn_method=list(idx=idx[i,,drop=FALSE],dist=d[i,,drop=FALSE]),
  n_threads=1,metric="cosine",min_dist=as.numeric(arg[2]),ret_model=project)
if (project) {
  model$nn_index <- NULL
  set.seed(as.integer(arg[1]))
  projected <- uwot::umap_transform(X=NULL,nn_method=list(idx=idx,dist=d),model=model,n_threads=1)
  write.table(projected,"projection",row.names=FALSE,col.names=FALSE)
  model <- model$embedding
}
write.table(model,"embedding",row.names=FALSE,col.names=FALSE)
