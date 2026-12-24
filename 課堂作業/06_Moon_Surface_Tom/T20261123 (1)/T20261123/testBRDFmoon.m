%% 月球表面隕石坑 3D 地形重建 (Shape from Shading - 月球專用版)
clear; clc; close all;

%% 步驟 1：讀取真實月球隕石坑照片（或自動生成擬真月球環形山影像）
[fileName, pathName] = uigetfile( ...
    {'*.png;*.jpg;*.jpeg;*.tif;*.bmp', '月球影像檔案 (*.png, *.jpg, *.jpeg, *.tif, *.bmp)'}, ...
    '請選擇月球隕石坑照片（若按取消，將自動生成高擬真月球隕石坑測試影像）');

if isequal(fileName, 0)
    fprintf('未選擇外部檔案，自動生成擬真月球表面隕石坑影像...\n');
    [I, Z_ref, L_est] = generateSyntheticLunarCrater(256);
    hasGroundTruth = true;
else
    imgRaw = imread(fullfile(pathName, fileName));
    if size(imgRaw, 3) == 3, imgRaw = rgb2gray(imgRaw); end
    I = im2double(imresize(imgRaw, [256 256]));
    % 均勻化背景亮度以消除低頻漸層干擾
    I = imadjust(I);
    hasGroundTruth = false;
    
    % 自動由影像明暗梯度分佈估計太陽光入射方向 L = (lx, ly, lz)
    L_est = estimateSunDirection(I);
    fprintf('自動估計太陽光入射方向向量 L = [%.3f, %.3f, %.3f]\n', L_est(1), L_est(2), L_est(3));
end

[N, ~] = size(I);
[X, Y] = meshgrid(linspace(-1, 1, N), linspace(-1, 1, N));

%% 步驟 2：Horn-Brooks 變分法迭代求解月表坡度梯度 (p, q)
maxIter = 400;      % 針對複雜環形山地形提高迭代次數
lambda  = 0.35;     % 平滑度約束權重（適度保留隕石坑邊緣銳利度）
p = zeros(N, N);
q = zeros(N, N);
avgKernel = [0 1 0; 1 0 1; 0 1 0] / 4;

fprintf('正在執行 Shape from Shading 月球地形坡度迭代求解...\n');
for iter = 1:maxIter
    p_avg = imfilter(p, avgKernel, 'replicate');
    q_avg = imfilter(q, avgKernel, 'replicate');
    
    denom = sqrt(p.^2 + q.^2 + 1);
    R = max(0, (-p*L_est(1) - q*L_est(2) + L_est(3)) ./ denom);
    
    dR_dp = (-L_est(1) * denom.^2 - p .* (-p*L_est(1) - q*L_est(2) + L_est(3))) ./ (denom.^3);
    dR_dq = (-L_est(2) * denom.^2 - q .* (-p*L_est(1) - q*L_est(2) + L_est(3))) ./ (denom.^3);
    
    err = (I - R);
    p = p_avg + (1 / (4 * lambda)) * err .* dR_dp;
    q = q_avg + (1 / (4 * lambda)) * err .* dR_dq;
    
    % 定期執行可積性投影，避免隕石坑深坑邊緣產生高度撕裂
    if mod(iter, 40) == 0
        [~, p, q] = frankotChellappa(p, q);
    end
end

%% 步驟 3：Frankot-Chellappa 傅立葉積分重建 3D 月球高程模型 (DEM)
[Z_dem, p, q] = frankotChellappa(p, q);
Z_dem = Z_dem * (2.5 / N); % 調整高程比例以呈現清晰立體起伏

% 計算月表法線貼圖
normFactor = sqrt(p.^2 + q.^2 + 1);
normalMap = cat(3, (-p./normFactor + 1)/2, (-q./normFactor + 1)/2, (1./normFactor + 1)/2);

%% 步驟 4：單一畫面整合視覺化（2D 衛星影像 -> 法線場 -> 等高線 -> 3D 月表模型）
fig = figure('Name', 'Lunar Crater 3D Shape from Shading', ...
    'Color', 'w', 'Units', 'normalized', 'Position', [0.04 0.08 0.92 0.82]);
t = tiledlayout(2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
title(t, '月球表面隕石坑 3D 地形重建系統 (Shape from Shading & Frankot-Chellappa DEM)', ...
    'FontSize', 14, 'FontWeight', 'bold');

% 【子圖 1】原始月球隕石坑影像
nexttile(1); imshow(I);
title('1. 輸入月球軌道衛星影像 I(x,y)', 'FontSize', 11, 'FontWeight', 'bold');

% 【子圖 2】反推的月表坡度法線圖
nexttile(2); imshow(normalMap);
title('2. 反推月表法線場 Normal Map', 'FontSize', 11, 'FontWeight', 'bold');

% 【子圖 3】月球地形等高線圖 (Topographic Contour)
nexttile(5);
contourf(X, -Y, Z_dem, 18); colormap(gca, turbo); colorbar; axis image;
title('3. 月球隕石坑高程等高線圖 (DEM)', 'FontSize', 11, 'FontWeight', 'bold');

% 【子圖 4】橫切面高程剖面圖 (Cross-Section Profile，觀察環形山碗狀結構)
nexttile(6);
midRow = round(N * 0.5);
plot(X(midRow, :), Z_dem(midRow, :), 'b-', 'LineWidth', 2, 'DisplayName', 'SfS 重建高程剖面');
if hasGroundTruth
    hold on;
    plot(X(midRow, :), Z_ref(midRow, :) - mean(Z_ref(:)) + mean(Z_dem(:)), ...
        'r--', 'LineWidth', 1.5, 'DisplayName', '真實地形剖面');
    legend('Location', 'best');
    hold off;
end
xlabel('水平距離 X'); ylabel('相對高度 Z');
title('4. 隕石坑中心橫切面高程剖面圖', 'FontSize', 11, 'FontWeight', 'bold');
grid on;

% 【子圖 5】右側大視窗：3D 月球表面隕石坑立體模型 (可用滑鼠旋轉)
ax3D = nexttile(3, [2 2]);
surf(X, -Y, Z_dem, repmat(I, [1 1 3]), 'EdgeColor', 'none', 'FaceColor', 'interp');
light('Position', [L_est(1)*5, -L_est(2)*5, L_est(3)*5], 'Style', 'infinite');
lighting gouraud; material dull;
axis equal vis3d; view([-35, 38]);
xlabel('X'); ylabel('Y'); zlabel('月表高程 Z');
title({'5. 重建 3D 月球表面隕石坑地形模型', '(可直接用滑鼠拖曳 360° 旋轉檢視環形山與中央峰)'}, ...
    'FontSize', 12, 'FontWeight', 'bold');
rotate3d(ax3D, 'on');

%% ==================== 局部輔助函數 ====================

function [I_sim, Z_lunar, L] = generateSyntheticLunarCrater(N)
    % 生成具備「主環形山坑壁、中央峰 (Central Peak) 與小型次生隕石坑」的真實月球地形
    [X, Y] = meshgrid(linspace(-1, 1, N), linspace(-1, 1, N));
    
    % 1. 主大型複雜隕石坑 (碗狀凹陷 + 隆起環形坑壁 + 中央峰)
    r1 = sqrt((X + 0.05).^2 + (Y + 0.05).^2);
    crater1 = -0.22 * exp(-(r1/0.32).^2.5) + ...         % 坑底凹陷
               0.11 * exp(-((r1 - 0.36)/0.075).^2) + ... % 環形隆起坑壁 (Rim)
               0.07 * exp(-(r1/0.07).^2);                % 撞擊回彈中央峰 (Central Peak)
           
    % 2. 中型與小型次生隕石坑
    r2 = sqrt((X - 0.45).^2 + (Y - 0.35).^2);
    crater2 = -0.14 * exp(-(r2/0.16).^2.2) + 0.06 * exp(-((r2 - 0.18)/0.04).^2);
    
    r3 = sqrt((X + 0.52).^2 + (Y - 0.42).^2);
    crater3 = -0.10 * exp(-(r3/0.12).^2.2) + 0.045 * exp(-((r3 - 0.135)/0.03).^2);
    
    r4 = sqrt((X - 0.38).^2 + (Y + 0.48).^2);
    crater4 = -0.08 * exp(-(r4/0.10).^2.2) + 0.035 * exp(-((r4 - 0.11)/0.025).^2);
    
    % 加上細微月壤微起伏雜訊
    rng(10);
    microRelief = imgaussfilt(randn(N, N), 2) * 0.004;
    Z_lunar = crater1 + crater2 + crater3 + crater4 + microRelief;
    
    % 模擬低角度斜射太陽光 (月球攝影最常見的強對比明暗角度)
    L = [-0.75, -0.35, 0.56];
    L = L / norm(L);
    
    [p, q] = gradient(Z_lunar, 2/N, 2/N);
    I_sim = max(0, (-p*L(1) - q*L(2) + L(3)) ./ sqrt(p.^2 + q.^2 + 1));
end

function L = estimateSunDirection(I)
    % 利用月球影像明暗梯度統計自動估算太陽光入射方位角
    [Ix, Iy] = gradient(imgaussfilt(I, 3));
    mag = sqrt(Ix.^2 + Iy.^2);
    mask = mag > quantile(mag(:), 0.75);
    lx = -mean(Ix(mask));
    ly = -mean(Iy(mask));
    normXY = sqrt(lx^2 + ly^2) + 1e-8;
    % 假設太陽仰角約 35 度 (cos(55°) ≈ 0.57)
    lx = (lx / normXY) * 0.82;
    ly = (ly / normXY) * 0.82;
    lz = 0.57;
    L = [lx, ly, lz] / norm([lx, ly, lz]);
end

function [Z, p_proj, q_proj] = frankotChellappa(p, q)
    [rows, cols] = size(p);
    [wx, wy] = meshgrid( ...
        (-floor(cols/2) : ceil(cols/2)-1) * (2*pi / cols), ...
        (-floor(rows/2) : ceil(rows/2)-1) * (2*pi / rows));
    wx = ifftshift(wx);
    wy = ifftshift(wy);
    P_fft = fft2(p);
    Q_fft = fft2(q);
    denom = wx.^2 + wy.^2 + 1e-8;
    Z_fft = (-1i * wx .* P_fft - 1i * wy .* Q_fft) ./ denom;
    Z_fft(1, 1) = 0;
    Z = real(ifft2(Z_fft));
    p_proj = real(ifft2(1i * wx .* Z_fft));
    q_proj = real(ifft2(1i * wy .* Z_fft));
end
