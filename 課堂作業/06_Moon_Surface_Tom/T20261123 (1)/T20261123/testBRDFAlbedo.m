%% 結合 Albedo 分解與 Cook-Torrance BRDF 之 3D 人臉重新打光 (Face Relighting)
clear; clc; close all;

%% 步驟 1：讀取人臉影像並提取純淨 Albedo 與皮膚遮罩
[fileName, pathName] = uigetfile( ...
    {'*.png;*.jpg;*.jpeg;*.bmp', '人臉影像檔案 (*.png, *.jpg, *.jpeg, *.bmp)'}, ...
    '請選擇一張正面人臉影像');
if isequal(fileName, 0), disp('已取消選擇檔案。'); return; end

imgRaw = imread(fullfile(pathName, fileName));
if size(imgRaw, 3) == 1, imgRaw = repmat(imgRaw, [1 1 3]); end
I = im2single(imresize(imgRaw, [256 256]));

% 1-1 提取皮膚遮罩 (Skin Mask)
ycbcr = rgb2ycbcr(I);
Cb = ycbcr(:,:,2); Cr = ycbcr(:,:,3);
skinMask = (Cb >= 0.30 & Cb <= 0.50) & (Cr >= 0.52 & Cr <= 0.68);
A_mask = imgaussfilt(single(skinMask), 4); % 平滑邊緣過渡

% 1-2 本質影像分解：去除原圖陰影，還原均勻打光的 Albedo
grayI = rgb2gray(I);
origShading = max(imgaussfilt(grayI, 25), 0.25); % 提取低頻原始光影
Albedo = I ./ repmat(origShading, [1 1 3]);
Albedo = Albedo * mean(origShading(:));          % 保持整體自然膚色亮度
Albedo = min(max(Albedo, 0), 1);

%% 步驟 2：建立 3D 人臉幾何高度場與表面法線圖 (Normal Map N)
[H, W, ~] = size(I);
[X, Y] = meshgrid(linspace(-1, 1, W), linspace(-1, 1, H));

% 結合臉部橢球輪廓與鼻樑、眼窩、唇部起伏建構近似 3D 深度圖 Z
Z_base  = sqrt(max(0, 1 - (X/0.62).^2 - (Y/0.82).^2));
Z_nose  = 0.22 * exp(-((X/0.11).^2 + ((Y-0.02)/0.22).^2));       % 鼻樑隆起
Z_eyes  = -0.08 * (exp(-(((X+0.22)/0.13).^2 + ((Y+0.12)/0.08).^2)) + ...
                   exp(-(((X-0.22)/0.13).^2 + ((Y+0.12)/0.08).^2))); % 雙眼眼窩凹陷
Z_mouth = 0.06 * exp(-((X/0.18).^2 + ((Y-0.28)/0.07).^2));        % 唇部微凸
Z_total = Z_base + Z_nose + Z_eyes + Z_mouth;

% 由高度場梯度計算每個像素的 3D 單位法線向量 N = (Nx, Ny, Nz)
[dZdx, dZdy] = gradient(Z_total, 2/W, 2/H);
Nx = -dZdx;
Ny = -dZdy;
Nz = ones(H, W);
normLen = sqrt(Nx.^2 + Ny.^2 + Nz.^2 + 1e-8);
Nx = Nx ./ normLen;
Ny = Ny ./ normLen;
Nz = Nz ./ normLen;

% 將法線轉換為標準 RGB 法線貼圖供視覺化顯示
normalVis = cat(3, (Nx+1)/2, (Ny+1)/2, (Nz+1)/2);

%% 步驟 3：定義 3 組虛擬光源，套用皮膚 BRDF 進行重新打光 (Relighting)
% 皮膚物理材質參數 (介電質, 帶有微細皮膚油脂高光)
roughness = 0.42; 
F0 = 0.04; 

% 設定三種打光情境：[光源方向 Lx, Ly, Lz] 與 [光源 RGB 強度]
lightConfigs = {
    struct('name', '情境 A：左側暖色夕陽打光', 'dir', [-0.85, -0.15, 0.50], 'color', [3.2, 2.5, 1.9]);
    struct('name', '情境 B：右側冷色棚燈打光', 'dir', [ 0.85, -0.20, 0.50], 'color', [2.1, 2.7, 3.4]);
    struct('name', '情境 C：頂部戲劇性聚光燈',   'dir', [ 0.00, -0.85, 0.52], 'color', [3.0, 2.9, 2.8])
};

relightedImgs = cell(1, 3);
for k = 1:3
    L_vec = lightConfigs{k}.dir / norm(lightConfigs{k}.dir);
    L_col = lightConfigs{k}.color;
    
    % 執行向量化 Cook-Torrance BRDF 整張人臉渲染
    renderedFace = renderSkinBRDF_Vectorized(Albedo, Nx, Ny, Nz, L_vec, L_col, roughness, F0);
    
    % 與背景融合 (非皮膚區域適度調暗以突顯打光氛圍)
    mask3 = repmat(A_mask, [1 1 3]);
    bgDarkened = I * 0.45;
    relightedImgs{k} = renderedFace .* mask3 + bgDarkened .* (1 - mask3);
end

%% 步驟 4：單一畫面整合視覺化
fig = figure('Name', 'Albedo + Cook-Torrance BRDF Face Relighting', ...
    'Color', 'w', 'Units', 'normalized', 'Position', [0.05 0.08 0.9 0.82]);
t = tiledlayout(2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
title(t, '基於 Albedo 分解與 Cook-Torrance BRDF 之 3D 人臉重新打光演算法', ...
    'FontSize', 14, 'FontWeight', 'bold');

% 上排：分解與幾何重建階段
nexttile(1); imshow(I);
title('1. 原始輸入人臉 I', 'FontSize', 11, 'FontWeight', 'bold');

nexttile(2); imshow(Albedo);
title('2. 提取純淨反照率 Albedo (去陰影底色)', 'FontSize', 11, 'FontWeight', 'bold');

nexttile(3); imshow(normalVis);
title('3. 重建 3D 臉部法線場 Normal Map (N)', 'FontSize', 11, 'FontWeight', 'bold');

% 下排：三種不同光源的 BRDF 重新打光結果
for k = 1:3
    nexttile(3 + k);
    imshow(relightedImgs{k});
    title(sprintf('4-%d. %s', k, lightConfigs{k}.name), 'FontSize', 11, 'FontWeight', 'bold');
end

%% ==================== 向量化皮膚 BRDF 渲染函數 ====================
function outRGB = renderSkinBRDF_Vectorized(albedo, Nx, Ny, Nz, L, lightRadiance, roughness, F0)
    % 視線向量 V 假設為正前方相機 [0, 0, 1]
    Vx = 0; Vy = 0; Vz = 1;
    
    % 半角向量 H = normalize(L + V)
    H = (L + [Vx, Vy, Vz]);
    H = H / norm(H);
    
    % 計算點積矩陣 (NdotL, NdotV, NdotH, VdotH)
    NdotL = max(Nx*L(1) + Ny*L(2) + Nz*L(3), 0);
    NdotV = max(Nz, 0.001);
    NdotH = max(Nx*H(1) + Ny*H(2) + Nz*H(3), 0);
    VdotH = max(dot([Vx, Vy, Vz], H), 0);
    
    % 1. 法線分布函數 D (GGX) -> 控制皮膚油脂高光擴散度
    alpha  = roughness^2;
    alpha2 = alpha^2;
    denomD = (NdotH.^2 * (alpha2 - 1) + 1);
    D = alpha2 ./ (pi * denomD.^2 + 1e-7);
    
    % 2. 菲涅爾方程式 F (Schlick Approximation) -> 臉部輪廓邊緣掠射反光增強
    F = F0 + (1 - F0) * (1 - VdotH)^5;
    
    % 3. 幾何遮蔽函數 G (Smith-GGX)
    k = ((roughness + 1)^2) / 8;
    G1_L = NdotL ./ (NdotL * (1 - k) + k + 1e-7);
    G1_V = NdotV ./ (NdotV * (1 - k) + k + 1e-7);
    G = G1_L .* G1_V;
    
    % 4. Cook-Torrance 鏡面高光項 (Specular)
    specular = (D .* G * F) ./ (4 * NdotV .* NdotL + 1e-7);
    
    % 5. 能量守恆漫反射項 (Diffuse = (1 - F) * Albedo / pi)
    kD = (1 - F);
    
    % 組合漫反射與鏡面高光，並加上微弱環境補光 (Ambient = 0.12)
    outRGB = zeros(size(albedo), 'single');
    for c = 1:3
        diffuse_c  = kD * (albedo(:,:,c) / pi);
        radiance_c = (diffuse_c + specular) * lightRadiance(c) .* NdotL + 0.12 * albedo(:,:,c);
        % 色調映射 (Reinhard) 與 Gamma 校正
        radiance_c = radiance_c ./ (radiance_c + 1);
        outRGB(:,:,c) = radiance_c .^ (1/2.2);
    end
end
