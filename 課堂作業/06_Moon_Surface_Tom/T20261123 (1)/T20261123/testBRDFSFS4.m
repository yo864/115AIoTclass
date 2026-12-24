%% 「蓮池互動裝置」SfS 3D 立體浮雕重建與原圖精準疊圖 (Overlay) 系統
clear; clc; close all;

%% 步驟 1：讀取原圖並保留原始彩色外觀與灰階分析影像
[fileName, pathName] = uigetfile( ...
    {'*.png;*.jpg;*.jpeg;*.tif;*.bmp', '影像檔案 (*.png, *.jpg, *.jpeg, *.bmp)'}, ...
    '請選擇要進行 SfS 3D 重建與疊圖的原圖');
if isequal(fileName, 0), disp('已取消選擇檔案。'); return; end

imgRaw = imread(fullfile(pathName, fileName));
if size(imgRaw, 3) == 1
    imgColorRaw = repmat(imgRaw, [1 1 3]);
    imgGrayRaw  = imgRaw;
else
    imgColorRaw = imgRaw;
    imgGrayRaw  = rgb2gray(imgRaw);
end

% 保留原始寬高比例縮放
[origH, origW] = size(imgGrayRaw);
targetW = 450;
targetH = round(targetW * (origH / origW));

I_color = im2double(imresize(imgColorRaw, [targetH, targetW]));
I_orig  = im2double(imresize(imgGrayRaw,  [targetH, targetW]));

% 對比度拉伸（若原圖為極暗文字圖，自動增強對比以便 SfS 提取筆畫輪廓）
I_enhanced = imadjust(I_orig, stretchlim(I_orig, [0.01 0.99]), [0 1]);

% 建立平滑高度明暗引導場供 SfS 迭代使用
I_smooth = imgaussfilt(I_enhanced, 2.0);
L_sun = [-0.45, -0.45, 0.77]; L_sun = L_sun / norm(L_sun);
[gx, gy] = gradient(I_smooth);
I_sfs = mat2gray(0.65 * I_smooth + 0.35 * max(0, (-gx*L_sun(1) - gy*L_sun(2) + 0.3*L_sun(3))));

%% 步驟 2：Horn-Brooks SfS 變分法迭代求解 3D 表面梯度 (p, q)
maxIter = 250;
lambda  = 0.35;
p = zeros(targetH, targetW);
q = zeros(targetH, targetW);
avgKernel = [0 1 0; 1 0 1; 0 1 0] / 4;

fprintf('正在執行 Shape from Shading 3D 表面梯度求解...\n');
for iter = 1:maxIter
    p_avg = imfilter(p, avgKernel, 'replicate');
    q_avg = imfilter(q, avgKernel, 'replicate');
    
    denom = sqrt(p.^2 + q.^2 + 1);
    R = max(0, (-p*L_sun(1) - q*L_sun(2) + L_sun(3)) ./ denom);
    
    dR_dp = (-L_sun(1)*denom.^2 - p.*(-p*L_sun(1) - q*L_sun(2) + L_sun(3))) ./ (denom.^3);
    dR_dq = (-L_sun(2)*denom.^2 - q.*(-p*L_sun(1) - q*L_sun(2) + L_sun(3))) ./ (denom.^3);
    
    err = (I_sfs - R);
    p = p_avg + (1 / (4 * lambda)) * err .* dR_dp;
    q = q_avg + (1 / (4 * lambda)) * err .* dR_dq;
    
    if mod(iter, 50) == 0
        [~, p, q] = frankotChellappa(p, q);
    end
end

%% 步驟 3：Frankot-Chellappa 積分重建 3D 高度場 Z 與重新打光陰影層
[Z_relief, p, q] = frankotChellappa(p, q);
Z_relief = mat2gray(Z_relief) * 0.16 + I_smooth * 0.14;
Z_relief = imgaussfilt(Z_relief, 1.0);

% 計算 3D 重新打光渲染圖 (用於 2D 浮雕光影疊加)
[dZdx, dZdy] = gradient(Z_relief, 2/targetW, 2/targetW);
normLen = sqrt(dZdx.^2 + dZdy.^2 + 1);
Nx = -dZdx ./ normLen; Ny = -dZdy ./ normLen; Nz = 1 ./ normLen;
shading3D = max(0.15, Nx*L_sun(1) + Ny*L_sun(2) + Nz*L_sun(3));

% 建立「原圖紋理 + 3D 浮雕光影」混合貼圖（若原圖太暗則自動適度提亮以看清疊合細節）
baseTex = I_color;
if mean(baseTex(:)) < 0.15
    baseTex = imadjust(baseTex, stretchlim(baseTex, [0.005 0.995]), [0.08 0.95]);
end
overlay2D = min(1, baseTex .* repmat(shading3D * 1.35, [1 1 3]));

%% 步驟 4：單一畫面整合呈現三種「3D 立體圖與原圖疊合」檢視模式
[X, Y] = meshgrid(linspace(-1, 1, targetW), linspace(-targetH/targetW, targetH/targetW, targetH));

fig = figure('Name', 'SfS 3D 立體圖與原圖精準疊圖呈現', ...
    'Color', 'w', 'Units', 'normalized', 'Position', [0.04 0.06 0.92 0.85]);
t = tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'normal');
title(t, 'Shape from Shading (SfS) 3D 立體重建與原圖精準疊合檢視', ...
    'FontSize', 14, 'FontWeight', 'bold');

% 【模式 1：左上】2D 平面光影浮雕疊圖 (原圖色彩 × 3D 法線打光陰影)
nexttile(1);
imshow(overlay2D);
title('1. 2D 疊圖：原圖紋理 × 3D 表面法線立體光影', 'FontSize', 11, 'FontWeight', 'bold');

% 【模式 2：右上】原圖 + 3D 高度等高線對位疊圖 (驗證筆畫邊界 100% 貼合)
nexttile(2);
imshow(baseTex); hold on;
contour(1:targetW, 1:targetH, Z_relief, 8, 'c-', 'LineWidth', 1.1);
hold off;
title('2. 對位驗證：原圖 + 3D 高度等高線疊合 (青色線條)', 'FontSize', 11, 'FontWeight', 'bold');

% 【模式 3：下方整排】3D 實體浮雕模型直接貼上原圖紋理 (可用滑鼠 360° 旋轉)
ax3D = nexttile(3, [1 2]);
surf(X, -Y, Z_relief, overlay2D, 'EdgeColor', 'none', 'FaceColor', 'interp');
light('Position', [-1.5, -1.5, 2.5], 'Color', [1 0.98 0.95], 'Style', 'infinite');
light('Position', [ 1.5,  1.2, 1.5], 'Color', [0.5 0.55 0.65], 'Style', 'infinite');
lighting gouraud; material dull;
axis equal vis3d; view([-16, 42]);
xlabel('X'); ylabel('Y'); zlabel('3D 浮雕高度 Z');
title({'3. 3D 實體疊圖：SfS 3D 幾何網格直接貼合原圖紋理', ...
       '（直接用滑鼠左鍵拖曳旋轉，可從任意側面檢視原圖文字的立體凸起高度）'}, ...
       'FontSize', 12, 'FontWeight', 'bold');
rotate3d(ax3D, 'on');

%% ==================== Frankot-Chellappa 梯度積分函數 ====================
function [Z, p_proj, q_proj] = frankotChellappa(p, q)
    [rows, cols] = size(p);
    [wx, wy] = meshgrid( ...
        (-floor(cols/2) : ceil(cols/2)-1) * (2*pi / cols), ...
        (-floor(rows/2) : ceil(rows/2)-1) * (2*pi / rows));
    wx = ifftshift(wx); wy = ifftshift(wy);
    P_fft = fft2(p); Q_fft = fft2(q);
    denom = wx.^2 + wy.^2 + 1e-8;
    Z_fft = (-1i * wx .* P_fft - 1i * wy .* Q_fft) ./ denom;
    Z_fft(1, 1) = 0;
    Z = real(ifft2(Z_fft));
    p_proj = real(ifft2(1i * wx .* Z_fft));
    q_proj = real(ifft2(1i * wy .* Z_fft));
end
