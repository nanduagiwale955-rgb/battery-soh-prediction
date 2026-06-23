% Step 1: Generate Synthetic Battery Data
num_cycles = 200;
voltage     = 3.7 - 0.005 * (1:num_cycles);
current     = 2 + 0.2 * rand(1, num_cycles);
temperature = 25 + 5 * rand(1, num_cycles);
s           = linspace(1, 0.7, num_cycles);


batterydata = table((1:num_cycles)', voltage', current', temperature', s', ...
    'VariableNames', {'cycle', 'voltage', 'current', 'temperature', 'SoH'});

disp(batterydata(1:10, :));

% Step 2: Feature Extraction
avg_voltage  = movmean(batterydata.voltage,      5);
var_current  = movvar(batterydata.current,       5);
avg_temp     = movmean(batterydata.temperature,  5);

features = table(avg_voltage, var_current, avg_temp, batterydata.SoH, ...
    'VariableNames', {'avg_voltage', 'var_current', 'avg_temp', 'SoH'});

% Step 3: Train-Test Split

train_size = round(0.7 * num_cycles;

X_train = table2array(features(1:train_size,          1:3));
Y_train = features.SoH(1:train_size);
X_test  = table2array(features(train_size+1:end,      1:3));
Y_test  = features.SoH(train_size+1:end);

% Step 4: Train AI Model (Random Forest Ensemble)
model = fitrensemble(X_train, Y_train, 'Method', 'Bag', 'NumLearningCycles', 50);

% Step 5: Make Predictions
Y_predict = predict(model, X_test);

% Step 6: Evaluate and Visualize
rmse = sqrt(mean((Y_test - Y_predict).^2));
fprintf('Root Mean Square Error: %.4f\n', rmse);

figure;
plot(Y_test,    'bo', 'DisplayName', 'True SoH');   hold on;
plot(Y_predict, 'rx', 'DisplayName', 'Predicted SoH');
legend('Location', 'best');
xlabel('Test Samples');
ylabel('State of Health');
title('Battery SoH Prediction');
grid on;
