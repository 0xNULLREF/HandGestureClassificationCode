MotionName = [{'Lateral Prehension'},{'Thumb Adduction'},{'Thumb and Little Finger Opposition'},...
              {'Thumb and Index Finger Opposition'},{'Thumb and Index Finger Extension'},{'Thumb and Little Finger Extension'},...
              {'Index and Middle Finger Extension'},{'Little Finger Extension'},{'Index Finger Extension'},...
              {'Thumb Finger Extension'},{'Wrist Extension'},{'Wrist Flexion'},...
              {'Forearm Supination'},{'Forearm Pronation'},{'Hand Open'},...
              {'Hand Close'}, {'Rest'}];

archivos = dir(fullfile("*.mat"));

[NSUB, NGES] = size(FeatSet);

% Número de características (primera celda no vacía)
primera = find(~cellfun(@isempty, FeatSet), 1);
NFEAT   = size(FeatSet{primera}, 2);

% Total de filas y preasignación
nFilas = sum(cellfun(@(c) size(c,1), FeatSet), 'all');
X = zeros(nFilas, NFEAT);
G = zeros(nFilas, 1);     % índice de gesto
S = zeros(nFilas, 1);     % índice de sujeto

r = 0;
for s = 1:NSUB
    for g = 1:NGES
        F = FeatSet{s,g};
        if isempty(F), continue; end
        n = size(F,1);
        X(r+1:r+n, :) = F;
        G(r+1:r+n)    = g;
        S(r+1:r+n)    = s;
        r = r + n;
    end
end

% Tabla final
T = array2table(X, 'VariableNames', "F" + (1:NFEAT));
T.Gesto  = categorical(G, 1:NGES, MotionName(1:NGES));
T.Sujeto = S;

% Quitar filas con NaN/Inf (el Classification Learner puede fallar con ellas)
bad = any(~isfinite(X), 2);
T(bad,:) = [];
idxTrain = ismember(T.Sujeto, 1:ceil(0.8*NSUB));

Ttrain = T(idxTrain, :);   Ttrain.Sujeto = [];
Ttest  = T(~idxTrain, :);  Ttest.Sujeto  = [];

