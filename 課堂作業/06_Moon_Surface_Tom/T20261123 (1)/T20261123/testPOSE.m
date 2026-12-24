clear; clc; close all;

%% 1. 相機內參數與外參數標定 (同前)
K = [800,   0, 320;
       0, 800, 240;
       0,   0,   1];

Xw = [0.0, 100.0, 100.0,   0.0];
Yw = [0.0,   0.0, 100.0, 100.0];
Xp = [240.00, 396.95, 401.21, 245.12];
Yp = [180.00, 175.04, 323.51, 336.10];

A = [];
for i = 1:4
    x = Xw(i); y = Yw(i); u = Xp(i); v = Yp(i);
    A = [A; -x, -y, -1, 0, 0, 0, u*x, u*y, u;
             0, 0, 0, -x, -y, -1, v*x, v*y, v];
end
[~, ~, V] = svd(A);
Ha = reshape(V(:, end), 3, 3)';
Ha = Ha / Ha(3, 3);

K_inv = inv(K);
lambda = (1/norm(K_inv*Ha(:,1)) + 1/norm(K_inv*Ha(:,2))) / 2;
r1 = lambda * (K_inv * Ha(:,1));
r2 = lambda * (K_inv * Ha(:,2));
[U_r, ~, V_r] = svd([r1, r2, cross(r1, r2)]);
Rwc = U_r * V_r';
twc = lambda * (K_inv * Ha(:,3));

%% 2. 建立 3D 花瓶模型 (世界座標系 -> 相機座標系)
t_profile = linspace(0, 2*pi, 15);
r_profile = 25 + 12 * sin(t_profile); % 花瓶曲線半徑 (mm)
[X_v, Y_v, Z_v] = cylinder(r_profile, 20);
Z_v = Z_v * 120; % 花瓶高度 120 mm
X_v = X_v + 50;  % 放置在標定板 (50, 50) 處
Y_v = Y_v + 50;

% 將花瓶所有頂點轉為 3xN 矩陣並轉換至相機座標系
pts_world = [X_v(:)'; Y_v(:)'; Z_v(:)'];
pts_cam_init = Rwc * pts_world + twc;

% 選出花瓶瓶口一個特徵點進行連續軌跡追蹤
track_idx = 15; 

%% 3. 模擬 25 幀連續剛體運動並投影至影像平面
num_steps = 25;
total_angle = deg2rad(35);          % 總旋轉角度 35 度
total_trans = [120; -40; -100];     % 總平移向量 (mm)

traj_3d = zeros(3, num_steps);
traj_2d = zeros(2, num_steps);

% 計算花瓶中心點以便繞自身中心旋轉
center_init = mean(pts_cam_init, 2);

for step = 1:num_steps
    alpha = (step - 1) / (num_steps - 1);
    theta = alpha * total_angle;
    
    % 複合旋轉 (繞 Y 軸 + 繞 Z 軸)
    Ry = [cos(theta), 0, sin(theta); 0, 1, 0; -sin(theta), 0, cos(theta)];
    Rz = [cos(theta*0.5), -sin(theta*0.5), 0; sin(theta*0.5), cos(theta*0.5), 0; 0, 0, 1];
    dRc = Ry * Rz;
    dtc = alpha * total_trans;
    
    % 更新花瓶所有 3D 點
    pts_cam_curr = dRc * (pts_cam_init - center_init) + center_init + dtc;
    
    % 記錄追蹤特徵點的 3D 與 2D 座標
    pt_3d = pts_cam_curr(:, track_idx);
    traj_3d(:, step) = pt_3d;
    
    pt_proj = K * pt_3d;
    traj_2d(:, step) = pt_proj(1:2) / pt_proj(3);
end

pts_cam_final = pts_cam_curr;

%% 4. 雙視窗專業級視覺化
figure('Position', [100, 100, 1200, 500], 'Color', 'w');

% --- 左圖：3D 相機空間與花瓶運動 ---
subplot(1, 2, 1); hold on; grid on; axis equal;
% 畫相機光心與視錐
plot3(0, 0, 0, 'ko', 'MarkerSize', 10, 'MarkerFaceColor', 'k');
text(0, 0, -30, 'Camera O_c', 'FontWeight', 'bold');
frustum_z = 150;
corners = K_inv * [0, 640, 640, 0; 0, 0, 480, 480; 1, 1, 1, 1] * frustum_z;
for c = 1:4
    plot3([0, corners(1,c)], [0, corners(2,c)], [0, corners(3,c)], 'b-', 'LineWidth', 1);
end
patch(corners(1,:), corners(2,:), corners(3,:), 'c', 'FaceAlpha', 0.15, 'EdgeColor', 'b');

% 畫初始花瓶 (綠色半透明網格) 與最終花瓶 (紅色實體網格)
surf(reshape(pts_cam_init(1,:), size(X_v)), reshape(pts_cam_init(2,:), size(Y_v)), reshape(pts_cam_init(3,:), size(Z_v)), ...
     'FaceColor', 'g', 'FaceAlpha', 0.25, 'EdgeColor', [0 0.6 0]);
surf(reshape(pts_cam_final(1,:), size(X_v)), reshape(pts_cam_final(2,:), size(Y_v)), reshape(pts_cam_final(3,:), size(Z_v)), ...
     'FaceColor', 'r', 'FaceAlpha', 0.5, 'EdgeColor', [0.6 0 0]);

% 畫 3D 特徵點空間弧線軌跡
plot3(traj_3d(1,:), traj_3d(2,:), traj_3d(3,:), 'k--', 'LineWidth', 2);
plot3(traj_3d(1,1), traj_3d(2,1), traj_3d(3,1), 'go', 'MarkerSize', 8, 'MarkerFaceColor', 'g');
plot3(traj_3d(1,end), traj_3d(2,end), traj_3d(3,end), 'ro', 'MarkerSize', 8, 'MarkerFaceColor', 'r');

xlabel('X_c (mm)'); ylabel('Y_c (mm)'); zlabel('Z_c (mm)');
title('3D 相機座標系：花瓶剛體運動與視錐');
view(35, 25);

% --- 右圖：2D 影像平面多點投影與漸層軌跡 ---
subplot(1, 2, 2); hold on; grid on;
% 投影初始與最終花瓶所有頂點雲
proj_init = K * pts_cam_init; proj_init = proj_init(1:2,:) ./ proj_init(3,:);
proj_final = K * pts_cam_final; proj_final = proj_final(1:2,:) ./ proj_final(3,:);

scatter(proj_init(1,:), proj_init(2,:), 12, [0.2 0.8 0.2], 'filled', 'MarkerFaceAlpha', 0.4);
scatter(proj_final(1,:), proj_final(2,:), 12, [0.9 0.2 0.2], 'filled', 'MarkerFaceAlpha', 0.6);

% 畫出特徵點 2D 連續曲線軌跡與時間漸層點
plot(traj_2d(1,:), traj_2d(2,:), 'k-', 'LineWidth', 1.5);
scatter(traj_2d(1,:), traj_2d(2,:), 45, 1:num_steps, 'filled', 'MarkerEdgeColor', 'k');
colormap(jet); cb = colorbar; cb.Label.String = '時間幀數 (Frame)';

plot(traj_2d(1,1), traj_2d(2,1), 'go', 'MarkerSize', 10, 'MarkerFaceColor', 'g', 'LineWidth', 1.5);
plot(traj_2d(1,end), traj_2d(2,end), 'ro', 'MarkerSize', 10, 'MarkerFaceColor', 'r', 'LineWidth', 1.5);

xlim([0 640]); ylim([0 480]);
set(gca, 'YDir', 'reverse');
xlabel('X_p (pixels)'); ylabel('Y_p (pixels)');
title('2D 影像平面：花瓶投影變形與特徵點軌跡');
legend('初始花瓶投影', '最終花瓶投影', '特徵點軌跡', 'Location', 'southwest');
