%% 菲涅爾方程式 (Fresnel Equations) 與光線折射/反射物理模擬
clear; clc; close all;

%% 1. 物理常數與介質參數設定 (對應投影片右側公式)
c = 3e8;                  % 真空光速 (m/s)
eps0 = 8.854e-12;         % 真空介電常數
mu0  = 4*pi*1e-7;         % 真空導磁率

% 介質 1（例如：空氣）
n1 = 1.0;                 

% 介質 2（例如：玻璃 n=1.5, kappa=0；或金屬銅 n=0.64, kappa=2.62 延續上一題 BRDF）
n2 = 1.5;                 % 實部折射率 n
kappa2 = 0.0;             % 消光係數 kappa（若為金屬可設為 > 0，例如銅為 2.62）
n2_tilde = n2 + 1i*kappa2;% 複數折射率 \tilde{n} = n + i*kappa

% 驗證公式：由介電常數與導磁率計算折射率 n_alpha = sqrt(eps*mu / (eps0*mu0))
eps_alpha = (n2^2) * eps0;
mu_alpha  = mu0;
n_calc = sqrt(eps_alpha * mu_alpha) / sqrt(eps0 * mu0);

% 驗證公式：光在介質中的傳播速度 v = c / n_tilde
v_medium = c / n2_tilde;

fprintf('--- 介質物理參數計算 ---\n');
fprintf('由電磁常數推算之折射率 n = %.4f\n', n_calc);
fprintf('光在介質 2 中的波速 v = %.4e m/s\n\n', real(v_medium));

%% 2. 單一入射角之司乃耳定律 (Snell's Law) 與反射波關係 b = r * a
theta_i_deg = 40;                     % 入射角 (度)
theta_i = deg2rad(theta_i_deg);       % 轉為弧度

% 反射角 theta_r = theta_i（投影片文字筆誤寫為 theta_t，物理上反射角等於入射角）
theta_r = theta_i;

% 司乃耳定律：n1 * sin(theta_i) = n2 * sin(theta_t)
sin_theta_t = (n1 / n2_tilde) * sin(theta_i);
theta_t = asin(sin_theta_t);          % 折射角（若為金屬則為複數角）

% 菲涅爾反射係數 (s 偏振與 p 偏振)
cos_i = cos(theta_i);
cos_t = sqrt(1 - sin_theta_t.^2);

r_s = (n1 * cos_i - n2_tilde * cos_t) / (n1 * cos_i + n2_tilde * cos_t);
r_p = (n2_tilde * cos_i - n1 * cos_t) / (n2_tilde * cos_i + n1 * cos_t);

% 反射率 Reflectance (R = |r|^2)
R_s = abs(r_s)^2;
R_p = abs(r_p)^2;
R_unpolarized = 0.5 * (R_s + R_p);    % 自然光（非偏振光）平均反射率

% 投影片公式：入射波振幅 a 與反射波振幅 b 的關係 (b = r * a)
a = 1.0;                              % 假設入射波單位振幅
b_s = r_s * a;                        % s 偏振反射波振幅
b_p = r_p * a;                        % p 偏振反射波振幅

fprintf('--- 入射角 %.1f 度之計算結果 ---\n', theta_i_deg);
fprintf('折射角 theta_t = %.2f 度\n', real(rad2deg(theta_t)));
fprintf('s偏振反射率 Rs = %.4f | p偏振反射率 Rp = %.4f | 平均反射率 R = %.4f\n', ...
    R_s, R_p, R_unpolarized);

%% 3. 掃描全角度 (0° ~ 90°) 並繪製投影片光路圖與菲涅爾反射曲線
angles_deg = linspace(0, 90, 500);
angles_rad = deg2rad(angles_deg);

sin_t_all = (n1 / n2_tilde) .* sin(angles_rad);
cos_i_all = cos(angles_rad);
cos_t_all = sqrt(1 - sin_t_all.^2);

rs_all = (n1 .* cos_i_all - n2_tilde .* cos_t_all) ./ (n1 .* cos_i_all + n2_tilde .* cos_t_all);
rp_all = (n2_tilde .* cos_i_all - n1 .* cos_t_all) ./ (n2_tilde .* cos_i_all + n1 .* cos_t_all);

Rs_curve = abs(rs_all).^2;
Rp_curve = abs(rp_all).^2;
R_avg_curve = 0.5 * (Rs_curve + Rp_curve);

%% 4. 視覺化呈現
figure('Name', 'Fresnel Equations Simulation', 'Color', 'w', 'Position', [100, 100, 1000, 420]);

% 【左圖】還原投影片左側完整光路圖（包含下方入射與反射光線）
subplot(1, 2, 1); hold on; axis equal;
plot([-1.5 1.5], [0 0], 'k-', 'LineWidth', 2);       % 介質交界面 (z = 0)
plot([0 0], [-1.3 1.3], 'k--', 'LineWidth', 1);      % 法線 (z 軸)

% 入射光線 k_i (從左下射向原點)
quiver(-sin(theta_i), -cos(theta_i), sin(theta_i), cos(theta_i), 0, 'b', 'LineWidth', 2, 'MaxHeadSize', 0.3);
% 反射光線 k_r (從原點射向右下)
quiver(0, 0, sin(theta_r), -cos(theta_r), 0, 'r', 'LineWidth', 2, 'MaxHeadSize', 0.3);
% 折射光線 k_t (從原點射向右上)
theta_t_real = real(theta_t);
quiver(0, 0, sin(theta_t_real), cos(theta_t_real), 0, 'g', 'LineWidth', 2, 'MaxHeadSize', 0.3);

text(-sin(theta_i)*0.7 - 0.35, -cos(theta_i)*0.7, 'Incoming \vec{k}_i', 'Color', 'b', 'FontWeight', 'bold');
text(sin(theta_r)*0.6 + 0.05, -cos(theta_r)*0.7, 'Reflected \vec{k}_r', 'Color', 'r', 'FontWeight', 'bold');
text(sin(theta_t_real)*0.6 + 0.05, cos(theta_t_real)*0.7, 'Transmitted \vec{k}_t', 'Color', [0 0.6 0], 'FontWeight', 'bold');
text(-1.4, 0.12, sprintf('介質 2 (n=%.2f, \\kappa=%.2f)', n2, kappa2), 'FontSize', 9);
text(-1.4, -0.15, sprintf('介質 1 (n=%.2f)', n1), 'FontSize', 9);
xlim([-1.5 1.5]); ylim([-1.3 1.3]);
title(sprintf('光線折射與反射幾何圖 (\\theta_i = %.0f°)', theta_i_deg));
xlabel('x'); ylabel('z'); grid on; hold off;

% 【右圖】菲涅爾反射率隨入射角變化曲線
subplot(1, 2, 2); hold on;
plot(angles_deg, Rs_curve, 'b-', 'LineWidth', 2, 'DisplayName', 'R_s (TE 偏振)');
plot(angles_deg, Rp_curve, 'r-', 'LineWidth', 2, 'DisplayName', 'R_p (TM 偏振)');
plot(angles_deg, R_avg_curve, 'k--', 'LineWidth', 1.8, 'DisplayName', 'R_{avg} (非偏振平均)');
plot(theta_i_deg, R_unpolarized, 'ko', 'MarkerFaceColor', 'y', 'MarkerSize', 7, 'DisplayName', '當前入射角');
xlabel('入射角 \theta_i (度)');
ylabel('反射率 Reflectance (R)');
title(sprintf('Fresnel 反射率曲線 (n=%.2f, \\kappa=%.2f)', n2, kappa2));
legend('Location', 'northwest');
ylim([0 1.05]); grid on; hold off;
