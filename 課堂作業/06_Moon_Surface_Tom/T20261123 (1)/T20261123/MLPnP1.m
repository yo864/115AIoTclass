clear; clc; close all;

%% 1. 載入真實標定檔案 (calibrationSession.mat) 並提取 K 與外參數
if exist('calibrationSession.mat', 'file')
    data = load('calibrationSession.mat');
elseif exist('matlab.mat', 'file')
    data = load('matlab.mat');
else
    error('找不到 calibrationSession.mat 或 matlab.mat，請確認檔案位於目前目錄！');
end

if isfield(data, 'calibrationSession')
    camParams = data.calibrationSession.CameraParameters;
elseif isfield(data, 'cameraParams')
    camParams = data.cameraParams;
else
    fields = fieldnames(data);
    camParams = data.(fields{1});
end

K_raw = camParams.K;
if K_raw(3, 1) > 10 || K_raw(3, 2) > 10
    K = K_raw';
else
    K = K_raw;
end

imgH = camParams.ImageSize(1);
imgW = camParams.ImageSize(2);
worldPts = camParams.WorldPoints;
imagePts = camParams.ReprojectedPoints(:, :, 1);
Xw = worldPts(:, 1)'; Yw = worldPts(:, 2)';
Xp = imagePts(:, 1)'; Yp = imagePts(:, 2)';

% 求解標定板外參數 (Rwc, twc)
K_inv = inv(K);
pts_norm = K_inv * [Xp; Yp; ones(size(Xp))];
A_cal = [];
for i = 1:length(Xw)
    x = Xw(i); y = Yw(i); u = pts_norm(1, i); v = pts_norm(2, i);
    A_cal = [A_cal; -x, -y, -1.0, 0.0, 0.0, 0.0, u*x, u*y, u;
                     0.0, 0.0, 0.0, -x, -y, -1.0, v*x, v*y, v];
end
[~, ~, V_cal] = svd(A_cal);
H_norm = reshape(V_cal(:, end), 3, 3)';
if H_norm(3, 3) < 0, H_norm = -H_norm; end
lambda = (1.0 / norm(H_norm(:, 1)) + 1.0 / norm(H_norm(:, 2))) / 2.0;
[U_r, ~, V_r] = svd([lambda*H_norm(:,1), lambda*H_norm(:,2), cross(lambda*H_norm(:,1), lambda*H_norm(:,2))]);
Rwc = U_r * V_r';
if det(Rwc) < 0, Rwc = U_r * diag([1.0, 1.0, -1.0]) * V_r'; end
twc = lambda * H_norm(:, 3);

%% 2. 建立 3D 花瓶特徵點並模擬剛體運動
board_size = max(max(Xw) - min(Xw), max(Yw) - min(Yw));
cx = mean(Xw); cy = mean(Yw);
vase_h = board_size * 0.55; vase_r = board_size * 0.16;
t_prof = linspace(0, 2*pi, 20);
r_prof = vase_r * (0.75 + 0.35 * sin(t_prof));
[X_v, Y_v, Z_v] = cylinder(r_prof, 24);

z_sign = sign(dot(Rwc * [0.0; 0.0; 1.0], -twc));
if z_sign == 0, z_sign = 1; end
Z_v = z_sign * Z_v * vase_h;
X_v = X_v + cx; Y_v = Y_v + cy;

pts_world_mesh = [X_v(:)'; Y_v(:)'; Z_v(:)'];
pts_cam_init   = Rwc * pts_world_mesh + twc;

feat_idx = round(linspace(1, size(pts_world_mesh, 2), 24));
points3D = pts_world_mesh(:, feat_idx);
nrPts = size(points3D, 2);

theta = deg2rad(30);
Ry = [cos(theta), 0.0, sin(theta); 0.0, 1.0, 0.0; -sin(theta), 0.0, cos(theta)];
Rz = [cos(theta*0.5), -sin(theta*0.5), 0.0; sin(theta*0.5), cos(theta*0.5), 0.0; 0.0, 0.0, 1.0];
dRc = Ry * Rz;
dtc = Rwc * [board_size * 0.22; -board_size * 0.15; z_sign * vase_h * 0.20];
center_init = mean(pts_cam_init, 2);

R_gt = dRc * Rwc;
t_gt = dRc * (twc - center_init) + center_init + dtc;
pts_cam_gt = R_gt * pts_world_mesh + t_gt;
X_feat_cam_gt = R_gt * points3D + t_gt;

rng(2026);
uv_proj = K * X_feat_cam_gt;
uv_clean = uv_proj(1:2, :) ./ uv_proj(3, :);

sigma_vec = ones(1, nrPts) * 1.0;
sigma_vec(1:6) = 6.0;
uv_obs = uv_clean + randn(2, nrPts) .* sigma_vec;

%% 3. Steffen Urban MLPnP 演算法求解
rays = K \ [uv_obs; ones(1, nrPts)];
v_bearing = rays ./ sqrt(sum(rays.^2, 1));

r = zeros(3, nrPts); s = zeros(3, nrPts);
Kll = eye(2 * nrPts, 2 * nrPts);
for i = 1:nrPts
    null_2d = null(v_bearing(:, i)');
    r(:, i) = null_2d(:, 1); s(:, i) = null_2d(:, 2);
    var_val = sigma_vec(i)^2;
    cov_mat = K \ diag([var_val, var_val, 0.0]) / K';
    Kll(2*i-1:2*i, 2*i-1:2*i) = inv(null_2d' * cov_mat * null_2d + eye(2) * 1e-12);
end

points3Dn = [points3D; ones(1, nrPts)];
A = zeros(2 * nrPts, 12);
for i = 1:nrPts
    A(2*i-1, 1:3) = r(1,i)*points3Dn(1:3,i)'; A(2*i, 1:3) = s(1,i)*points3Dn(1:3,i)';
    A(2*i-1, 4:6) = r(2,i)*points3Dn(1:3,i)'; A(2*i, 4:6) = s(2,i)*points3Dn(1:3,i)';
    A(2*i-1, 7:9) = r(3,i)*points3Dn(1:3,i)'; A(2*i, 7:9) = s(3,i)*points3Dn(1:3,i)';
    A(2*i-1, 10:12) = r(:,i)';                A(2*i, 10:12) = s(:,i)';
end

[~, ~, v1] = svd(A' * Kll * A);
tout1 = v1(10:12, end);
P_init = reshape(v1(1:9, end), 3, 3)';
scalefact = (abs(norm(P_init(1,:)) * norm(P_init(2,:)) * norm(P_init(3,:))))^(1/3);
[U2, ~, V2] = svd(P_init);
R_init = U2 * V2';
if det(R_init) < 0, R_init = -R_init; end
tout = tout1 ./ scalefact;

T1 = [R_init, tout]; T2 = [R_init, -tout];
diff1 = 0; diff2 = 0;
for te = 1:6
    vec1 = T1 * [points3D(:, te); 1]; res1 = vec1 / norm(vec1);
    vec2 = T2 * [points3D(:, te); 1]; res2 = vec2 / norm(vec2);
    diff1 = diff1 + (1 - dot(res1, v_bearing(:, te)));
    diff2 = diff2 + (1 - dot(res2, v_bearing(:, te)));
end
if diff1 < diff2, T_curr = T1; else, T_curr = T2; end

R_opt = T_curr(1:3, 1:3); t_opt = T_curr(1:3, 4);
ang_init = acos(max(-1.0, min(1.0, (trace(R_opt) - 1.0) / 2.0)));
w_opt = (ang_init / (2 * sin(ang_init))) * [R_opt(3,2)-R_opt(2,3); R_opt(1,3)-R_opt(3,1); R_opt(2,1)-R_opt(1,2)];
x_state = [w_opt; t_opt];

prev_cost = inf; eps_step = 1e-7;
for gn_iter = 1:10
    th = norm(x_state(1:3)); ax_k = x_state(1:3) / th;
    Kx = [0, -ax_k(3), ax_k(2); ax_k(3), 0, -ax_k(1); -ax_k(2), ax_k(1), 0];
    Rc = eye(3) + sin(th)*Kx + (1 - cos(th))*(Kx*Kx);
    tc = x_state(4:6);
    
    res = zeros(2 * nrPts, 1);
    for i = 1:nrPts
        p = Rc * points3D(:, i) + tc; p_hat = p / norm(p);
        res(2*i - 1) = r(:, i)' * p_hat; res(2*i) = s(:, i)' * p_hat;
    end
    cost = 0.5 * (res' * Kll * res);
    if abs(prev_cost - cost) < 1e-6, break; end
    prev_cost = cost;
    
    J = zeros(2 * nrPts, 6);
    for k = 1:6
        xp = x_state; xp(k) = xp(k) + eps_step;
        thp = norm(xp(1:3)); ax_kp = xp(1:3) / thp;
        Kxp = [0, -ax_kp(3), ax_kp(2); ax_kp(3), 0, -ax_kp(1); -ax_kp(2), ax_kp(1), 0];
        Rp = eye(3) + sin(thp)*Kxp + (1 - cos(thp))*(Kxp*Kxp);
        tp = xp(4:6);
        res_p = zeros(2 * nrPts, 1);
        for i = 1:nrPts
            pp = Rp * points3D(:, i) + tp; pp_hat = pp / norm(pp);
            res_p(2*i - 1) = r(:, i)' * pp_hat; res_p(2*i) = s(:, i)' * pp_hat;
        end
        J(:, k) = (res_p - res) / eps_step;
    end
    dx = -(J' * Kll * J + eye(6) * 1e-4) \ (J' * Kll * res);
    x_state = x_state + dx;
    if norm(dx) < 1e-6, break; end
end

th_f = norm(x_state(1:3)); ax_kf = x_state(1:3) / th_f;
Kxf = [0, -ax_kf(3), ax_kf(2); ax_kf(3), 0, -ax_kf(1); -ax_kf(2), ax_kf(1), 0];
R_mlpnp = eye(3) + sin(th_f)*Kxf + (1 - cos(th_f))*(Kxf*Kxf);
t_mlpnp = x_state(4:6);

rot_err_deg    = rad2deg(acos(max(-1.0, min(1.0, (trace(R_gt' * R_mlpnp) - 1.0) / 2.0))));
trans_err_mm   = norm(t_gt - t_mlpnp);
pts_cam_est    = R_mlpnp * pts_world_mesh + t_mlpnp;
X_feat_cam_est = R_mlpnp * points3D + t_mlpnp;
uv_reproj      = K * X_feat_cam_est; uv_reproj = uv_reproj(1:2, :) ./ uv_reproj(3, :);
reproj_err_px  = mean(vecnorm(uv_obs(:, 7:end) - uv_reproj(:, 7:end)));

%% 4. 三欄式「雙 3D 立體視覺化」(先強制開啟 3D 視角)
figure('Units', 'normalized', 'OuterPosition', [0.03, 0.1, 0.94, 0.8], 'Color', 'w');

% 左欄文字面板
info_str = sprintf([ ...
    '【Steffen Urban MLPnP 結果】\n' ...
    'GN 迭代次數: %d 次 | 代價: %.2e\n\n' ...
    '【真實平移 t_gt (mm)】\n[%7.2f, %7.2f, %7.2f]\n\n' ...
    '【MLPnP 估計平移 t_est】\n[%7.2f, %7.2f, %7.2f]\n\n' ...
    '【MLPnP 估計旋轉 R_est】\n' ...
    '[%6.3f %6.3f %6.3f]\n[%6.3f %6.3f %6.3f]\n[%6.3f %6.3f %6.3f]\n\n' ...
    '【最大似然權重精度分析】\n' ...
    '旋轉角度誤差: %.4f °\n平移位置誤差: %.4f mm\n內點重投影誤差: %.3f px' ], ...
    gn_iter, prev_cost, t_gt, t_mlpnp, R_mlpnp', rot_err_deg, trans_err_mm, reproj_err_px);

annotation('textbox', [0.015, 0.12, 0.245, 0.78], 'String', info_str, ...
           'FontName', 'FixedWidth', 'FontSize', 9, 'BackgroundColor', [0.95, 0.98, 0.95], ...
           'EdgeColor', [0.2, 0.5, 0.2], 'LineWidth', 1.2, 'VerticalAlignment', 'middle');

board_cam = Rwc * [Xw; Yw; zeros(size(Xw))] + twc;
board_corners_c = Rwc * [min(Xw), max(Xw), max(Xw), min(Xw); min(Yw), min(Yw), max(Yw), max(Yw); 0,0,0,0] + twc;

% 右欄 3D 圖 (先畫右圖，確保一定完整出現！)
ax2 = axes('Position', [0.67, 0.12, 0.31, 0.78]);
view(ax2, 3); hold(ax2, 'on'); grid(ax2, 'on');
patch(ax2, board_corners_c(1,:), board_corners_c(2,:), board_corners_c(3,:), [0.85, 0.85, 0.95], 'FaceAlpha', 0.4, 'EdgeColor', 'b');
plot3(ax2, board_cam(1,:), board_cam(2,:), board_cam(3,:), 'b.', 'MarkerSize', 10);
surf(ax2, reshape(pts_cam_init(1,:), size(X_v)), reshape(pts_cam_init(2,:), size(Y_v)), reshape(pts_cam_init(3,:), size(Z_v)), 'FaceColor', 'g', 'FaceAlpha', 0.2, 'EdgeColor', 'none');
surf(ax2, reshape(pts_cam_gt(1,:), size(X_v)), reshape(pts_cam_gt(2,:), size(Y_v)), reshape(pts_cam_gt(3,:), size(Z_v)), 'FaceColor', 'c', 'FaceAlpha', 0.45, 'EdgeColor', [0.0, 0.4, 0.8]);
mesh(ax2, reshape(pts_cam_est(1,:), size(X_v)), reshape(pts_cam_est(2,:), size(Y_v)), reshape(pts_cam_est(3,:), size(Z_v)), 'FaceColor', 'none', 'EdgeColor', 'r', 'LineStyle', '--', 'LineWidth', 1.2);
plot3(ax2, X_feat_cam_gt(1,:), X_feat_cam_gt(2,:), X_feat_cam_gt(3,:), 'bo', 'MarkerSize', 5, 'MarkerFaceColor', 'b');
plot3(ax2, X_feat_cam_est(1,:), X_feat_cam_est(2,:), X_feat_cam_est(3,:), 'r*', 'MarkerSize', 6);
axis(ax2, 'equal'); view(ax2, 40, 25);
xlabel(ax2, 'X_c (mm)'); ylabel(ax2, 'Y_c (mm)'); zlabel(ax2, 'Z_c (mm)');
title(ax2, '3D 特寫：初始(綠) → 真實(藍) vs MLPnP(紅)');

% 中欄 3D 圖 (相機光心 + 3D 影像平面 + 花瓶全景)
ax1 = axes('Position', [0.31, 0.12, 0.31, 0.78]);
view(ax1, 3); hold(ax1, 'on'); grid(ax1, 'on');
plot3(ax1, 0, 0, 0, 'ko', 'MarkerSize', 9, 'MarkerFaceColor', 'k');
axis_len = norm(twc) * 0.16;
quiver3(ax1, 0,0,0, axis_len,0,0, 'r', 'LineWidth', 2);
quiver3(ax1, 0,0,0, 0,axis_len,0, 'g', 'LineWidth', 2);
quiver3(ax1, 0,0,0, 0,0,axis_len, 'b', 'LineWidth', 2);

img_plane_z = norm(twc) * 0.35;
img_corners = K_inv * [0, imgW, imgW, 0; 0, 0, imgH, imgH; 1, 1, 1, 1] * img_plane_z;
for c = 1:4, plot3(ax1, [0, img_corners(1,c)], [0, img_corners(2,c)], [0, img_corners(3,c)], 'b--'); end
patch(ax1, img_corners(1,:), img_corners(2,:), img_corners(3,:), 'c', 'FaceAlpha', 0.2, 'EdgeColor', 'b');

obs_3d_plane = (K_inv * [uv_obs; ones(1, nrPts)]) * img_plane_z;
rep_3d_plane = (X_feat_cam_est ./ X_feat_cam_est(3,:)) * img_plane_z;
plot3(ax1, obs_3d_plane(1, :), obs_3d_plane(2, :), obs_3d_plane(3, :), 'bo', 'MarkerSize', 4);
