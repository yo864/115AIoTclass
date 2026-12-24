clear; clc; close all;
% Camera localization: simulated 3D landmarks, PnP + RANSAC
rng(42);
N=150; F=30; K=[600 0 320;0 600 240;0 0 1];
map=[20*(rand(N,1)-0.5),8*(rand(N,1)-0.5),5+45*rand(N,1)];
intrinsics=cameraIntrinsics([600 600],[320 240],[480 640]);
gt=zeros(F,3); est=nan(F,3); ratio=nan(F,1); pixelRMSE=nan(F,1);
for f=1:F
    z=(f-1)*0.8; C=[2.5*sin(0.15*z),1.5,z]; gt(f,:)=C;
    yaw=atan2(0.375*cos(0.15*z),1);
    R=[cos(yaw) 0 -sin(yaw);0 1 0;sin(yaw) 0 cos(yaw)];
    % Proper rotation, world Y axis points down, camera Z points forward.
    pc=R*(map-C)'; uv=K*pc; uv=(uv(1:2,:)./uv(3,:))';
    ok=pc(3,:)'>1 & uv(:,1)>=1 & uv(:,1)<=640 & uv(:,2)>=1 & uv(:,2)<=480;
    W=map(ok,:); U=uv(ok,:)+randn(sum(ok),2); n=size(W,1);
    if n<6, continue; end
    bad=randperm(n,round(0.3*n)); U(bad,:)=[640*rand(numel(bad),1),480*rand(numel(bad),1)];
    [orientation,location,inliers,status]=estimateWorldCameraPose(U,W,intrinsics, ...
        'MaxReprojectionError',3,'Confidence',99.9,'MaxNumTrials',1500);
    if status~=0, continue; end
    est(f,:)=location; ratio(f)=100*nnz(inliers)/n;
    [rot,trans]=cameraPoseToExtrinsics(orientation,location);
    projected=worldToImage(intrinsics,rot,trans,W(inliers,:));
    pixelRMSE(f)=sqrt(mean(sum((projected-U(inliers,:)).^2,2)));
end
err=vecnorm(est-gt,2,2); valid=isfinite(err);
fprintf('Valid frames: %d/%d\n',nnz(valid),F);
fprintf('Mean position error: %.4f m\n',mean(err(valid)));
fprintf('Position RMSE: %.4f m\n',sqrt(mean(err(valid).^2)));
fprintf('Mean inlier ratio: %.2f %%\n',mean(ratio(valid)));
fprintf('Mean inlier reprojection RMSE: %.3f px\n',mean(pixelRMSE(valid)));
figure('Color','w'); subplot(1,2,1); hold on; grid on; axis equal;
scatter3(map(:,1),map(:,3),-map(:,2),12,[.6 .6 .6],'filled');
plot3(gt(:,1),gt(:,3),-gt(:,2),'b-','LineWidth',2); plot3(est(:,1),est(:,3),-est(:,2),'r--o');
xlabel('X (m)'); ylabel('Z (m)'); zlabel('-Y (m)'); title('3D trajectory'); legend('Landmarks','Ground truth','PnP + RANSAC'); view(35,30);
subplot(1,2,2); hold on; grid on; axis equal; plot(gt(:,1),gt(:,3),'b-','LineWidth',2); plot(est(:,1),est(:,3),'r--o'); xlabel('X (m)'); ylabel('Z (m)'); title('Top view'); legend('Ground truth','Estimated');
exportgraphics(gcf,'matlab_trajectory.png','Resolution',180);
figure('Color','w'); plot(1:F,err,'o-'); grid on; xlabel('Frame'); ylabel('Position error (m)'); title('Localization error'); exportgraphics(gcf,'matlab_error.png','Resolution',180);
writetable(table((1:F)',gt(:,1),gt(:,2),gt(:,3),est(:,1),est(:,2),est(:,3),err,ratio,pixelRMSE,'VariableNames',{'Frame','GT_X','GT_Y','GT_Z','Est_X','Est_Y','Est_Z','Error_m','Inlier_pct','Reproj_RMSE_px'}),'matlab_results.csv');
