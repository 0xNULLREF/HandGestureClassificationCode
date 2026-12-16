%% LATENCIA_MODELO  -  Prueba de latencia de un modelo exportado de Classification Learner
%
% Requisitos en el workspace:
%   trainedModel : modelo exportado desde la app
%   Ttest        : tabla de test (predictores + variable 'Gesto'), en orden
%                  temporal (sujeto -> gesto -> muestra), sin la columna 'Sujeto'
%
% Mide:
%   1) Tiempo de computo por ventana (prediccion y, opcionalmente, features)
%   2) Rendimiento en lote vs. ventana a ventana
%   3) Simulacion de streaming con suavizado causal
%   4) Retraso de decision tras un cambio de gesto
%   5) Falsos positivos en Rest y estabilidad de la salida
%   6) Latencia total estimada

clc; close all;

%% ===================== CONFIGURACION =====================
ventana_s   = 0.200;    % longitud de la ventana (s)
paso_s      = 0.15;    % paso entre ventanas (s)
nSuav       = 5;        % ventanas del voto por mayoria (causal)
nRep        = 500;      % ventanas individuales para medir tiempos
nWarmup     = 20;       % llamadas de calentamiento
holdVent    = 3;        % ventanas seguidas correctas para dar la decision por estable
maxBusqueda = 40;       % ventanas maximas a buscar tras cada transicion
claseRest   = 'Rest';   % nombre de la clase de reposo

% OPCIONAL: funcion que calcula las features de UNA ventana cruda.
% Ejemplo: featFun = @(w) miExtraccion(w);   (debe devolver 1 x NFEAT)
% Deja [] si no la tienes; entonces solo se mide la prediccion.
featFun      = [];
fs           = 2048;
nCanales     = 16;
ventanaCruda = randn(round(ventana_s*fs), nCanales);   % sustituye por una ventana real
models = struct('SVM_kernel',SVM_kernel, ...
                'Wide_Neural_Network', Wide_Neural_Network, ...
                'Logistic_Regression_Kernel', Logistic_Regression_Kernel, ...
                'Linear_SVM',Linear_SVM, ...
                'Efficient_Linear_SVM',Efficient_Linear_SVM, ...
                'Efficient_Logistic_Regression',Efficient_Logistic_Regression, ...
                'Narrow_Neural_Network',Narrow_Neural_Network);
nombres = fieldnames(models);

% ===================== [ANADIDO] INICIALIZACION DEL RESUMEN =====================
R = struct('Modelo',{},'CompMed_ms',{},'CompP95_ms',{},'AccSinSuav',{},'AccSuav',{}, ...
           'RetrMed_ms',{},'RetrP90_ms',{},'SinEstab_pct',{},'FP_Rest_pct',{}, ...
           'CambEsp_pct',{},'LatTotMed_ms',{},'LatTotP90_ms',{});
% =================================================================================

%% ===================== PREPARACION =====================
for i = 1:numel(nombres)
nombre = nombres{i};
trainedModel = models.(nombre);            
fprintf('\nModelo: %s\n', nombre);
assert(exist('trainedModel','var')==1, 'Falta trainedModel en el workspace.');
assert(exist('Ttest','var')==1,        'Falta Ttest en el workspace.');

nombresPred = setdiff(Ttest.Properties.VariableNames, {'Gesto','Sujeto'}, 'stable');
Xtest = Ttest(:, nombresPred);
ytrue = Ttest.Gesto;
cats  = categories(ytrue);
nVent = height(Xtest);
fprintf('Ventanas de test: %d | Predictores: %d | Clases: %d\n\n', nVent, numel(nombresPred), numel(cats));

%% ===================== 1) TIEMPO DE COMPUTO POR VENTANA =====================
nRep = min(nRep, nVent);
idx  = randperm(nVent, nRep);

% Calentamiento (la primera llamada siempre es mas lenta)
for k = 1:nWarmup
    trainedModel.predictFcn(Xtest(idx(mod(k-1,nRep)+1), :));
    if ~isempty(featFun), featFun(ventanaCruda); end
end

t_pred = zeros(nRep,1);
t_feat = zeros(nRep,1);

for k = 1:nRep
    xk = Xtest(idx(k), :);          % una sola ventana (tabla de 1 fila)

    if ~isempty(featFun)
        tic; featFun(ventanaCruda); t_feat(k) = toc;
    end

    tic; trainedModel.predictFcn(xk); t_pred(k) = toc;
end

t_tot = t_feat + t_pred;

fprintf('--- 1) Computo por ventana (%d repeticiones) ---\n', nRep);
imprimir('Prediccion', t_pred);
if ~isempty(featFun), imprimir('Features  ', t_feat); end
imprimir('Total      ', t_tot);

pctPaso = 100 * prctile(t_tot,95) / paso_s;
fprintf('P95 total = %.1f %% del paso entre ventanas (%.0f ms) -> %s\n\n', ...
    pctPaso, 1e3*paso_s, ternario(pctPaso < 20, 'OK (<20 %)', 'REVISAR (>=20 %)'));

%% ===================== 2) LOTE vs. VENTANA A VENTANA =====================
tic; yfit_lote = trainedModel.predictFcn(Xtest); t_lote = toc;
fprintf('--- 2) Lote ---\n');
fprintf('Todo el test en lote: %.2f s (%.3f ms/ventana)\n', t_lote, 1e3*t_lote/nVent);
fprintf('Ventana a ventana (mediana): %.3f ms/ventana\n\n', 1e3*median(t_pred));

%% ===================== 3) SIMULACION DE STREAMING =====================
% Predicciones en orden temporal (se reutilizan las del lote; son identicas)
yfit  = categorical(yfit_lote, cats);
yf_n  = double(yfit);
yt_n  = double(ytrue);

% Suavizado causal: moda de las ultimas nSuav ventanas
ys_n  = modaCausal(yf_n, nSuav);

acc_raw  = mean(yf_n == yt_n);
acc_suav = mean(ys_n == yt_n);
fprintf('--- 3) Precision ventana a ventana ---\n');
fprintf('Sin suavizado: %.2f %% | Con suavizado causal (N=%d): %.2f %%\n\n', ...
    100*acc_raw, nSuav, 100*acc_suav);

%% ===================== 4) RETRASO DE DECISION TRAS CAMBIO DE GESTO =====================
cambios = find(diff(yt_n) ~= 0) + 1;     % inicio de cada bloque nuevo
cambios = cambios(:);
finBloque = [cambios(2:end)-1; nVent];    % fin de cada bloque

retrasos = nan(numel(cambios),1);         % en numero de ventanas
for i = 1:numel(cambios)
    ini    = cambios(i);
    clase  = yt_n(ini);
    fin    = min([ini + maxBusqueda, finBloque(i)]);
    for j = 0:(fin - ini - holdVent + 1)
        tramo = ys_n(ini+j : ini+j+holdVent-1);
        if all(tramo == clase)
            retrasos(i) = j;
            break
        end
    end
end

retr_s  = retrasos * paso_s;
nFallos = sum(isnan(retrasos));

fprintf('--- 4) Retraso de decision (%d transiciones) ---\n', numel(cambios));
fprintf('Mediana: %.0f ms | P90: %.0f ms | Max: %.0f ms\n', ...
    1e3*median(retr_s,'omitnan'), 1e3*prctile(retr_s,90), 1e3*max(retr_s));
fprintf('Transiciones que nunca se estabilizan: %d de %d (%.1f %%)\n\n', ...
    nFallos, numel(cambios), 100*nFallos/numel(cambios));

%% ===================== 5) REST Y ESTABILIDAD =====================
fprintf('--- 5) Rest y estabilidad ---\n');
iRest = find(strcmp(cats, claseRest));
if ~isempty(iRest)
    mRest = (yt_n == iRest);
    fpRaw  = mean(yf_n(mRest) ~= iRest);
    fpSuav = mean(ys_n(mRest) ~= iRest);
    fprintf('Falsos positivos en Rest: %.2f %% (sin suavizar) | %.2f %% (suavizado)\n', ...
        100*fpRaw, 100*fpSuav);
else
    fprintf('No se encontro la clase "%s" en las categorias.\n', claseRest);
end

% Cambios espurios de clase dentro de bloques de gesto sostenido
ini_b = [1; cambios];
fin_b = [cambios-1; nVent];
camb_raw = 0; camb_suav = 0; nTrans = 0;
for b = 1:numel(ini_b)
    seg = ini_b(b):fin_b(b);
    if numel(seg) < 2, continue; end
    camb_raw  = camb_raw  + sum(diff(yf_n(seg)) ~= 0);
    camb_suav = camb_suav + sum(diff(ys_n(seg)) ~= 0);
    nTrans    = nTrans + numel(seg) - 1;
end
fprintf('Cambios espurios por ventana: %.2f %% (sin suavizar) | %.2f %% (suavizado)\n\n', ...
    100*camb_raw/nTrans, 100*camb_suav/nTrans);

%% ===================== 6) LATENCIA TOTAL ESTIMADA =====================
lat_comp = prctile(t_tot, 95);
lat_dec  = median(retr_s, 'omitnan');
lat_total_med = ventana_s + lat_comp + lat_dec;
lat_total_p90 = ventana_s + lat_comp + prctile(retr_s, 90);

fprintf('--- 6) Latencia total estimada ---\n');
fprintf('Ventana (%.0f ms) + computo P95 (%.2f ms) + retraso de decision\n', ...
    1e3*ventana_s, 1e3*lat_comp);
fprintf('Latencia total (mediana): %.0f ms | (P90): %.0f ms\n', ...
    1e3*lat_total_med, 1e3*lat_total_p90);
fprintf('Objetivo orientativo: <= 300 ms (ideal <= 200 ms) -> %s\n', ...
    ternario(lat_total_p90 <= 0.300, 'CUMPLE', 'NO CUMPLE'));

%% ===================== GRAFICAS =====================
figure('Name','Latencia del modelo','Position',[100 100 1100 380]);

subplot(1,3,1);
histogram(1e3*t_tot, 30);
xline(1e3*prctile(t_tot,95), 'r--', 'P95');
xlabel('Tiempo de computo (ms)'); ylabel('Frecuencia');
title('Computo por ventana');

subplot(1,3,2);
histogram(1e3*retr_s, 'BinWidth', 1e3*paso_s);
xlabel('Retraso de decision (ms)'); ylabel('Transiciones');
title('Retraso tras cambio de gesto');

subplot(1,3,3);
n = min(nVent, 600);
plot(yt_n(1:n), 'k', 'LineWidth', 1.5); hold on;
plot(yf_n(1:n), '.', 'Color', [0.8 0.3 0.3]);
plot(ys_n(1:n), 'b', 'LineWidth', 1);
legend('Real','Prediccion','Suavizada','Location','best');
xlabel('Ventana'); ylabel('Clase');
title('Salida en streaming (primeras ventanas)');

% ===================== [ANADIDO] GUARDAR FILA DEL RESUMEN =====================
% Se usa R(end+1) y no el indice i, porque i se reutiliza en el bucle de
% transiciones de la seccion 4.
fpTab = NaN;
if exist('fpSuav','var') && ~isempty(iRest), fpTab = 100*fpSuav; end

R(end+1).Modelo       = string(nombre);
R(end).CompMed_ms     = 1e3*median(t_tot);
R(end).CompP95_ms     = 1e3*lat_comp;
R(end).AccSinSuav     = 100*acc_raw;
R(end).AccSuav        = 100*acc_suav;
R(end).RetrMed_ms     = 1e3*median(retr_s,'omitnan');
R(end).RetrP90_ms     = 1e3*prctile(retr_s,90);
R(end).SinEstab_pct   = 100*nFallos/numel(cambios);
R(end).FP_Rest_pct    = fpTab;
R(end).CambEsp_pct    = 100*camb_suav/nTrans;
R(end).LatTotMed_ms   = 1e3*lat_total_med;
R(end).LatTotP90_ms   = 1e3*lat_total_p90;
% ==============================================================================
end

% ===================== [ANADIDO] TABLA RESUMEN =====================
Resumen = struct2table(R);
disp(' ');
disp('==================== RESUMEN DE MODELOS ====================');
disp(Resumen);
% ====================================================================

%% ===================== FUNCIONES AUXILIARES =====================
function imprimir(nombre, t)
    fprintf('%s: mediana %.3f ms | P95 %.3f ms | max %.3f ms\n', ...
        nombre, 1e3*median(t), 1e3*prctile(t,95), 1e3*max(t));
end

function ys = modaCausal(y, N)
    % Moda de las ultimas N ventanas (solo pasado). En caso de empate
    % gana la clase mas reciente entre las empatadas.
    y  = y(:);
    n  = numel(y);
    ys = y;
    for i = 1:n
        w = y(max(1, i-N+1):i);
        clases = unique(w);
        cuentas = arrayfun(@(c) sum(w == c), clases);
        cand = clases(cuentas == max(cuentas));
        % elegir la candidata vista mas recientemente
        for k = numel(w):-1:1
            if any(cand == w(k))
                ys(i) = w(k);
                break
            end
        end
    end
end

function s = ternario(cond, a, b)
    if cond, s = a; else, s = b; end
end
