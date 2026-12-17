# Numeric-only bridge. No user expressions are interpolated into the R process.
y <- t(as.matrix(read.table("counts",sep="\t",header=FALSE)))
x <- as.matrix(read.table("design",sep="\t",header=FALSE))
colnames(x)[1:2] <- c("(Intercept)","Traj")
fit <- glmGamPoi::glm_gp(y,design=x,size_factors=FALSE,on_disk=FALSE,verbose=FALSE)
res <- glmGamPoi::test_de(fit,contrast="Traj",verbose=FALSE)
names(res)[2] <- "p_Traj"
write.table(res[,setdiff(names(res),"name")],"tests",sep="\t",row.names=FALSE,quote=FALSE)
write.table(fit$Beta,"beta",sep="\t",row.names=FALSE,col.names=FALSE,quote=FALSE)
