% Test 1 Gaze Data: 3 Pickups + 3 Placements with Moderate Noise

gaze_data = [];

% === Pickup 1: Block at [25, 45] ===
for i = 1:20
    t = i / 20;
    x = t * 25 + randn() * 1.5;
    y = t * 45 + randn() * 1.5;
    gaze_data = [gaze_data; x, y];
end
for i = 1:40
    x = 25 + randn() * 2;
    y = 45 + randn() * 2;
    gaze_data = [gaze_data; x, y];
end

% === Place 1: Open Space [35, 25] ===
for i = 1:15
    t = i / 15;
    x = (1 - t) * 25 + t * 35 + randn() * 1.5;
    y = (1 - t) * 45 + t * 25 + randn() * 1.5;
    gaze_data = [gaze_data; x, y];
end
for i = 1:40
    x = 35 + randn() * 2;
    y = 25 + randn() * 2;
    gaze_data = [gaze_data; x, y];
end

% === Pickup 2: Block at [55, 75] ===
for i = 1:15
    t = i / 15;
    x = (1 - t) * 35 + t * 55 + randn() * 1.5;
    y = (1 - t) * 25 + t * 75 + randn() * 1.5;
    gaze_data = [gaze_data; x, y];
end
for i = 1:40
    x = 55 + randn() * 2;
    y = 75 + randn() * 2;
    gaze_data = [gaze_data; x, y];
end

% === Place 2: Open Space [65, 55] ===
for i = 1:15
    t = i / 15;
    x = (1 - t) * 55 + t * 65 + randn() * 1.5;
    y = (1 - t) * 75 + t * 55 + randn() * 1.5;
    gaze_data = [gaze_data; x, y];
end
for i = 1:40
    x = 65 + randn() * 2;
    y = 55 + randn() * 2;
    gaze_data = [gaze_data; x, y];
end

% === Pickup 3: Block at [75, 35] ===
for i = 1:15
    t = i / 15;
    x = (1 - t) * 65 + t * 75 + randn() * 1.5;
    y = (1 - t) * 55 + t * 35 + randn() * 1.5;
    gaze_data = [gaze_data; x, y];
end
for i = 1:40
    x = 75 + randn() * 2;
    y = 35 + randn() * 2;
    gaze_data = [gaze_data; x, y];
end

% === Place 3: Open Space [85, 65] ===
for i = 1:15
    t = i / 15;
    x = (1 - t) * 75 + t * 85 + randn() * 1.5;
    y = (1 - t) * 35 + t * 65 + randn() * 1.5;
    gaze_data = [gaze_data; x, y];
end
for i = 1:40
    x = 85 + randn() * 2;
    y = 65 + randn() * 2;
    gaze_data = [gaze_data; x, y];
end

csvwrite('simulated_gaze.csv', gaze_data);
disp('✅ Test 1 pick-and-place gaze data written to simulated_gaze.csv');
