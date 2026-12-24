clear; clc; close all;

%% 1. 載入真實標定檔案並自動校準 K 格式
if exist('calibrationSession.mat', 'file')
    data = load('calibrationSession.mat');
elseif exist('matlab.mat', 'file')
    data = load('matlab.mat');
else
    error('找不到 calibrationSession.mat 或 matlab.mat！');
end

if isfield(data, 'calibrationSession')
    camParams = data.calibrationSession.CameraParameters;
elseif isfield(data, 'cameraParams')
    camParams = data.cameraParams;
else
    fields = fieldnames(data);
    camParams = data.(fields{1});
end

% 自動確保 K 為標準上三角矩陣 (主點 cx, cy 位於第 3 行)
K_raw = camParams.K;
if K_raw(3, 1) > 10 || K_raw(3, 2) > 10
    K = K_raw';
else
    K = K_raw;
end

imgH = camParams.ImageSize(1);
imgW = camParams.ImageSize(2);

worldPts = camParams.WorldPoints;                 % N x 2 (mm)
imagePts = camParams.ReprojectedPoints(:, :, 1);  % N x 2 (pixels)
Xw = worldPts(:, 1)';
Yw = worldPts(:, 2)';
Xp = imagePts(:, 1)';
Yp = imagePts(:, 2)';

%% 2. 精準求解真實外參數 (Rwc, twc)，確保 Zc > 0
K_inv = inv(K);
pts_img_h = [Xp; Yp; ones(size(Xp))];
pts_norm = K_inv * pts_img_h;

A = [];
for i = 1:length(Xw)
    x = Xw(i); y = Yw(i);
    u = pts_norm(1, i); v = pts_norm(2, i);
    A = [A; -x, -y, -1,  0,  0,  0, u*x, u*y, u;
             0,  0,  0, -x, -y, -1, v*x, v*y, v];
end
[~, ~, V] = svd(A);
H_norm = reshape(V(:, end), 3, 3)';

if H_norm(3, 3) < 0
    H_norm = -H_norm;
end

lambda = (1 / norm(H_norm(:, 1)) + 1 / norm(H_norm(:, 2))) / 2;
r1 = lambda * H_norm(:, 1);
r2 = lambda * H_norm(:, 2);
r3 = cross(r1, r2);
[U_r, ~, V_r] = svd([r1, r2, r3]);
Rwc = U_r * V_r';
if det(Rwc) < 0
    Rwc = U_r * diag([1.0, 1.0, -1.0]) * V_r';
end
twc = lambda * H_norm(:, 3);

%% 3. 建立 3D 花瓶模型並轉換至相機座標系
board_w = max(Xw) - min(Xw);
board_h = max(Yw) - min(Yw);
board_size = max(board_w, board_h);

cx = mean(Xw);
cy = mean(Yw);

vase_h = board_size * 0.55;
vase_r = board_size * 0.16;
t_prof = linspace(0, 2*pi, 20);
r_prof = vase_r * (0.75 + 0.35 * sin(t_prof));
[X_v, Y_v, Z_v] = cylinder(r_prof, 24);

n_cam = Rwc * [0.0; 0.0; 1.0];
z_sign = sign(dot(n_cam, -twc));
if z_sign == 0, z_sign = 1; end

Z_v = z_sign * Z_v * vase_h;
X_v = X_v + cx;
Y_v = Y_v + cy;

pts_world = [X_v(:)'; Y_v(:)'; Z_v(:)'];
pts_cam_init = Rwc * pts_world + twc;

%% 4. 模擬 25 幀 3D 剛體運動 (旋轉 + 平移)
num_steps = 25;
total_angle = deg2rad(35);
move_dir = Rwc * [board_size * 0.22; -board_size * 0.15; z_sign * vase_h * 0.25];

track_idx = 20;
traj_3d = zeros(3, num_steps);
center_init = mean(pts_cam_init, 2);

for step = 1:num_steps
    alpha = (step - 1) / (num_steps - 1);
    theta = alpha * total_angle;
    
    Ry = [cos(theta), 0, sin(theta); 0, 1, 0; -sin(theta), 0, cos(theta)];
    Rz = [cos(theta*0.5), -sin(theta*0.5), 0; sin(theta*0.5), cos(theta*0.5), 0; 0, 0, 1];
    dRc = Ry * Rz;
    dtc = alpha * move_dir;
    
    pts_cam_curr = dRc * (pts_cam_init - center_init) + center_init + dtc;
    traj_3d(:, step) = pts_cam_curr(:, track_idx);
end
pts_cam_final = pts_cam_curr;

board_cam = Rwc * [Xw; Yw; zeros(size(Xw))] + twc;
board_corners_w = [min(Xw), max(Xw), max(Xw), min(Xw);
                   min(Yw), min(Yw), max(Yw), max(Yw);
                   0.0,     0.0,     0.0,     0.0];
board_corners_c = Rwc * board_corners_w + twc;

%% 5. 三欄式無遮擋視覺化：左欄參數面板 ＋ 中欄3D全景 ＋ 右欄3D局部特寫
figure('Units', 'normalized', 'OuterPosition', [0.03, 0.1, 0.94, 0.8], 'Color', 'w');

% --- 最左側獨立區域 [0.01, 0.15, 0.24, 0.72]：完全不遮擋任何圖片 ---
param_str = sprintf([ ...
    '【相機內參數矩陣 K】\n' ...
    '[%7.1f %7.1f %7.1f]\n' ...
    '[%7.1f %7.1f %7.1f]\n' ...
    '[%7.1f %7.1f %7.1f]\n\n' ...
    '【相機外參數 R_wc | t_wc】\n' ...
    '[%5.2f %5.2f %5.2f |%6.1f]\n' ...
    '[%5.2f %5.2f %5.2f |%6.1f]\n' ...
    '[%5.2f %5.2f %5.2f |%6.1f]\n\n' ...
    '【剛體運動增量 (25幀)】\n' ...
    '總旋轉角: 35.0° (Ry*Rz)\n' ...
    '總平移量 Δt_c (mm):\n' ...
    '[%6.1f, %6.1f, %6.1f]' ], ...
    K(1,1), K(1,2), K(1,3), ...
    K(2,1), K(2,2), K(2,3), ...
    K(3,1), K(3,2), K(3,3), ...
    Rwc(1,1), Rwc(1,2), Rwc(1,3), twc(1), ...
    Rwc(2,1), Rwc(2,2), Rwc(2,3), twc(2), ...
    Rwc(3,1), Rwc(3,2), Rwc(3,3), twc(3), ...
    move_dir(1), move_dir(2), move_dir(3));

annotation('textbox', [0.015, 0.18, 0.245, 0.68], 'String', param_str, ...
           'FontName', 'FixedWidth', 'FontSize', 9.5, 'BackgroundColor', [0.97, 0.97, 0.92], ...
           'EdgeColor', [0.3, 0.3, 0.3], 'LineWidth', 1.2, 'VerticalAlignment', 'middle');

% --- 中間圖區 [0.31, 0.12, 0.31, 0.78]：3D 相機座標系全景 ---
axes('Position', [0.31, 0.12, 0.31, 0.78]); hold on; grid on; axis equal;

plot3(0, 0, 0, 'ko', 'MarkerSize', 9, 'MarkerFaceColor', 'k');
text(0, 0, -norm(twc)*0.05, 'Camera O_c', 'FontWeight', 'bold', 'FontSize', 9);
axis_len = norm(twc) * 0.16;
quiver3(0,0,0, axis_len,0,0, 'r', 'LineWidth', 2, 'MaxHeadSize', 0.5);
quiver3(0,0,0, 0,axis_len,0, 'g', 'LineWidth', 2, 'MaxHeadSize', 0.5);
quiver3(0,0,0, 0,0,axis_len, 'b', 'LineWidth', 2, 'MaxHeadSize', 0.5);

img_plane_z = norm(twc) * 0.35;
img_corners = K_inv * [0, imgW, imgW, 0; 0, 0, imgH, imgH; 1, 1, 1, 1] * img_plane_z;
for c = 1:4
    plot3([0, img_corners(1,c)], [0, img_corners(2,c)], [0, img_corners(3,c)], 'b--', 'LineWidth', 1);
end
patch(img_corners(1,:), img_corners(2,:), img_corners(3,:), 'c', 'FaceAlpha', 0.25, 'EdgeColor', 'b', 'LineWidth', 1.5);
text(img_corners(1,1), img_corners(2,1), img_corners(3,1), ' Image Plane', 'Color', 'b', 'FontWeight', 'bold', 'FontSize', 8);

proj_init_3d  = (pts_cam_init ./ pts_cam_init(3,:)) * img_plane_z;
proj_final_3d = (pts_cam_final ./ pts_cam_final(3,:)) * img_plane_z;
proj_board_3d = (board_cam ./ board_cam(3,:)) * img_plane_z;
plot3(proj_board_3d(1,:), proj_board_3d(2,:), proj_board_3d(3,:), 'b.', 'MarkerSize', 5);
plot3(proj_init_3d(1,:),  proj_init_3d(2,:),  proj_init_3d(3,:),  'g.', 'MarkerSize', 4);
plot3(proj_final_3d(1,:), proj_final_3d(2,:), proj_final_3d(3,:), 'r.', 'MarkerSize', 4);

patch(board_corners_c(1,:), board_corners_c(2,:), board_corners_c(3,:), ...
      [0.85, 0.85, 0.95], 'FaceAlpha', 0.5, 'EdgeColor', 'b', 'LineWidth', 1.5);
plot3(board_cam(1,:), board_cam(2,:), board_cam(3,:), 'b.', 'MarkerSize', 9);

surf(reshape(pts_cam_init(1,:), size(X_v)), reshape(pts_cam_init(2,:), size(Y_v)), reshape(pts_cam_init(3,:), size(Z_v)), ...
     'FaceColor', 'g', 'FaceAlpha', 0.45, 'EdgeColor', [0.0, 0.5, 0.0]);
surf(reshape(pts_cam_final(1,:), size(X_v)), reshape(pts_cam_final(2,:), size(Y_v)), reshape(pts_cam_final(3,:), size(Z_v)), ...
     'FaceColor', 'r', 'FaceAlpha', 0.75, 'EdgeColor', [0.5, 0.0, 0.0]);
plot3(traj_3d(1,:), traj_3d(2,:), traj_3d(3,:), 'k-', 'LineWidth', 2);

xlabel('X_c (mm)'); ylabel('Y_c (mm)'); zlabel('Z_c (深度 mm)');
title('3D 相機座標系全景');
view(35, 20);

% --- 最右側圖區 [0.67, 0.12, 0.31, 0.78]：3D 局部特寫 ---
axes('Position', [0.67, 0.12, 0.31, 0.78]); hold on; grid on; axis equal;
patch(board_corners_c(1,:), board_corners_c(2,:), board_corners_c(3,:), ...
      [0.85, 0.85, 0.95], 'FaceAlpha', 0.4, 'EdgeColor', 'b', 'LineWidth', 1.5);
plot3(board_cam(1,:), board_cam(2,:), board_cam(3,:), 'b.', 'MarkerSize', 12);

surf(reshape(pts_cam_init(1,:), size(X_v)), reshape(pts_cam_init(2,:), size(Y_v)), reshape(pts_cam_init(3,:), size(Z_v)), ...
     'FaceColor', 'g', 'FaceAlpha', 0.45, 'EdgeColor', [0.0, 0.5, 0.0]);
surf(reshape(pts_cam_final(1,:), size(X_v)), reshape(pts_cam_final(2,:), size(Y_v)), reshape(pts_cam_final(3,:), size(Z_v)), ...
     'FaceColor', 'r', 'FaceAlpha', 0.75, 'EdgeColor', [0.5, 0.0, 0.0]);
plot3(traj_3d(1,:), traj_3d(2,:), traj_3d(3,:), 'k--', 'LineWidth', 2.5);

xlabel('X_c (mm)'); ylabel('Y_c (mm)'); zlabel('Z_c (mm)');
title('3D 局部特寫：花瓶剛體運動軌跡');
view(40, 25);
