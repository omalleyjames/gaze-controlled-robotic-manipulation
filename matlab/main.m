% Gaze-Based Robot Simulation with Logical Stacking (Flat Display)
clear; clc; close all;

% Load Gaze Data from CSV file
gazeData = readmatrix('simulated_gaze.csv'); % [x, y] coordinates of gaze per frame

% Setup simulation window and axis
figure('Name', 'Gaze-Based Robot Simulation', 'NumberTitle', 'off');
axis equal;                % Keep aspect ratio consistent
axis([0 100 0 100]);       % Workspace bounds
hold on;                   % Hold on to allow multiple objects to be drawn

% Define 3 blocks with ID, position, color, graphical handle and state flags
blocks = [
    struct('id', 1, 'position', [20, 40], 'color', 'r', 'handle', [], 'picked', false, 'placed', false),
    struct('id', 2, 'position', [55, 65], 'color', 'b', 'handle', [], 'picked', false, 'placed', false),
    struct('id', 3, 'position', [70, 30], 'color', 'g', 'handle', [], 'picked', false, 'placed', false)
];

blockSize = [10, 10];  % Width and height of each block

% === Simulated Robot Hand ===
robotHandPos = [50, 50];  % Initial position of robot hand
robotHand = rectangle('Position', [robotHandPos, 6, 6], ...
                      'FaceColor', [0.3 0.6 1], ...    % Light blue hand
                      'EdgeColor', 'k', ...
                      'Curvature', [1 1]);             % Make it circular

% Pre-draw a floating block (used when a block is held)
floatingBlock = rectangle('Position', [-10, -10, 10, 10], ... % Initially hidden
                          'FaceColor', 'none', 'EdgeColor', 'k', ...
                          'LineStyle', '--', 'LineWidth', 1.5, ...
                          'Visible', 'off');

% Draw each block in workspace
for i = 1:length(blocks)
    pos = blocks(i).position;
    blocks(i).handle = rectangle('Position', [pos, blockSize], ...
                                 'FaceColor', blocks(i).color, ...
                                 'EdgeColor', 'k');   % Store graphical handle
    blocks(i).originalColor = blocks(i).color;        % Backup for resetting color later
end

% Gaze cursor (filtered and raw)
gazeCursor = plot(0, 0, 'ko', 'MarkerSize', 10, 'MarkerFaceColor', 'y');  % Yellow dot for filtered gaze
rawGaze = plot(0, 0, 'rx', 'MarkerSize', 8, 'LineWidth', 1.5);            % Red X for raw data

% Initialize map to track stacking (key = x,y string, value = stack count)
stacks = containers.Map();

% === Simulation State Variables ===
fixationHistory = [];        % List of past gaze points for fixation analysis
gripperClosed = false;       % Flag indicating gripper state
holding = false;             % Whether robot is currently holding a block
heldBlockId = -1;            % ID of the currently held block
fixationStart = 0;           % Start time of fixation
fixationThreshold = 2;       % Seconds to confirm fixation
fixated = false;             % Whether fixation is currently confirmed
fixatedPos = [0, 0];         % Position where user is currently fixating
lastFiltered = [NaN, NaN];   % Last filtered gaze point
lastRaw = [NaN, NaN];        % Last raw gaze point

% Initialize Kalman filter instance for smoothing gaze
kalman = AdaptiveKalmanFilter();

tic;  % Start timer for the simulation loop


for i = 1:size(gazeData, 1)
    noise_level = 1;
    raw_x = gazeData(i, 1);
    raw_y = gazeData(i, 2);

    % Apply adaptive Kalman filter to gaze input
    kalman = kalman.adapt_noise(raw_x, raw_y);         % Adjust filter noise dynamically
    kalman = kalman.predict();                         % Predict next state
    [kalman, gx, gy] = kalman.correct(raw_x, raw_y);   % Correct with actual gaze input

    % Visualize raw gaze trail (red line)
    if ~isnan(lastRaw(1))
        line([lastRaw(1), raw_x], [lastRaw(2), raw_y], ...
             'Color', [1 0 0], 'LineStyle', '-', 'LineWidth', 1.5);
    end
    lastRaw = [raw_x, raw_y];

    % Visualize filtered gaze trail (green line)
    if ~isnan(lastFiltered(1))
        line([lastFiltered(1), gx], [lastFiltered(2), gy], ...
             'Color', [0 1 0], 'LineStyle', '-', 'LineWidth', 2);
    end
    lastFiltered = [gx, gy];

    % === Robot Hand Motion ===
    speed = 1.2;
    direction = [gx, gy] - robotHandPos;  % Move toward filtered gaze point
    if norm(direction) > 0.5
        direction = direction / norm(direction);
        robotHandPos = robotHandPos + direction * speed;
    end
    set(robotHand, 'Position', [robotHandPos - 3, 6, 6]);  % Update robot hand position

    % Floating block follows robot hand if currently holding
    if holding && gripperClosed
        floatingPos = [robotHandPos(1) - 5, robotHandPos(2) - 5, 10, 10];
        set(floatingBlock, 'Position', floatingPos);
        uistack(floatingBlock, 'top');
    end

    % Update gaze cursor visuals
    set(gazeCursor, 'XData', gx, 'YData', gy);
    uistack(gazeCursor, 'top');
    set(rawGaze, 'XData', raw_x, 'YData', raw_y);
    uistack(rawGaze, 'top');

    currentTime = toc;

    % === Fixation Detection Logic ===
    % Start new fixation if gaze jumps significantly
    if i == 1 || isempty(fixationHistory) || norm([gx, gy] - fixationHistory(end, :)) > 3
        fixationHistory = [gx, gy];  % Restart fixation
        fixationStart = currentTime;
        fixated = false;
    elseif (currentTime - fixationStart) > fixationThreshold
        fixationHistory = [fixationHistory; gx, gy];  % Continue fixation
        fixated = true;
    end

    % === Fixation Action Triggered ===
    if fixated
        blockId = getFixatedBlock(gx, gy, blocks, blockSize, heldBlockId);  % Check which block is fixated
        latestFix = fixationHistory(end, :);
        fprintf("Fixation confirmed at (%.2f, %.2f)\n", latestFix(1), latestFix(2));

        % Skip if outside workspace
        if latestFix(1) < 0 || latestFix(1) > 100 || latestFix(2) < 0 || latestFix(2) > 100
            fprintf("⚠️ Fixation rejected: outside workspace bounds.\n\n");
            fixationHistory = [];
            fixated = false;
            fixationStart = toc;
            continue;
        end

        % Simulate visual confirmation (e.g. object detection overlay)
        if blockId ~= -1
            simulateObjectDetection(blockId, blocks, blockSize);
        else
            fprintf("No block detected at fixation.\n");
        end

        % === Object Interaction Based on Holding State ===
        if holding
            % If holding a block, place it on another block or workspace
            if ~isempty(fixationHistory)
                avgFix = mean(fixationHistory, 1);
                fprintf("Fixation avg for placement: (%.2f, %.2f)\n", avgFix(1), avgFix(2));
            end

            if blockId ~= -1
                % Place on another block
                targetPos = blocks(blockId).position;
                [blocks, gripperClosed, stacks] = placeBlock(blocks, heldBlockId, targetPos, stacks, gazeCursor, rawGaze, floatingBlock);
            else
                % Place directly on table at fixated position
                latestFix = fixationHistory(end, :);
                [blocks, gripperClosed, stacks] = placeBlock(blocks, heldBlockId, latestFix-5, stacks, gazeCursor, rawGaze, floatingBlock);
            end

            % Reset hold state
            holding = false;
            heldBlockId = -1;

        else
            % If not holding, attempt pickup
            if blockId ~= -1
                [blocks, gripperClosed, stacks, pickedId] = pickBlock(blocks, blockId, stacks, floatingBlock);
                holding = true;
                heldBlockId = pickedId;
            else
                fprintf("No block to pick up. No action taken.\n");
            end
        end

        % Reset fixation state
        fixationHistory = [];
        fixated = false;
        fixationStart = toc;
    end

    drawnow;
    pause(0.05);  % Delay for smoother simulation
end

function id = getFixatedBlock(gx, gy, blocks, blockSize, excludeId)
    % Identifies which block is currently fixated by the user
    % Excludes any block currently being held by the robot
    
    id = -1;  % Default = no fixation match
    for i = 1:length(blocks)
        if blocks(i).id == excludeId  % Skip the block currently held
            continue;
        end
        if strcmp(get(blocks(i).handle, 'Visible'), 'off')
            continue;  % Skip invisible blocks (i.e., already picked)
        end
        pos = blocks(i).position;
        % Check if gaze lies within this block's area
        if gx >= pos(1) && gx <= pos(1) + blockSize(1) && ...
           gy >= pos(2) && gy <= pos(2) + blockSize(2)
            id = i;  % Match found
            return;
        end
    end
end

function [blocks, gripperClosed, stacks, topId] = pickBlock(blocks, gazeId, stacks, floatingBlock)
    % Picks a block based on fixation ID and stack state
    % Handles stacked visibility and updates floating block color
    
    pos = blocks(gazeId).position;
    key = posKey(pos);  % Create a string key from position for stack map

    if isKey(stacks, key)
        stack_ids = stacks(key);   % Retrieve stack at this position
        topId = stack_ids(1);      % Select topmost block (first in list)
        stack_ids(1) = [];         % Remove top from stack
        stacks(key) = stack_ids;   % Update stack map
    else
        topId = gazeId;  % If no stack, use fixated block directly
    end

    % Hide picked block and mark as picked
    set(blocks(topId).handle, 'Visible', 'off');
    blocks(topId).picked = true;

    % If stack has more blocks, make next one visible
    if isKey(stacks, key)
        remaining_ids = stacks(key);
        if ~isempty(remaining_ids)
            nextTop = remaining_ids(1);
            set(blocks(nextTop).handle, 'Visible', 'on');
        end
    end

    % Simulate grip visuals
    disp(['Gripping Block ', num2str(topId), '...']);
    pause(0.5);
    set(floatingBlock, 'FaceColor', blocks(topId).originalColor, 'Visible', 'on');
    gripperClosed = true;
    disp(['Picked Block ', num2str(topId)]);
end



function [blocks, gripperClosed, stacks] = placeBlock(blocks, id, newPos, stacks, gazeCursor, rawGaze, floatingBlock)
    % Places the held block at the given position
    % Updates stack logic and block visibility

    blocks(id).position = newPos;          % Set block position
    blocks(id).picked = false;
    blocks(id).placed = true;

    key = posKey(newPos);                  % Generate key for stack tracking
    if isKey(stacks, key)
        stacks(key) = [id, stacks(key)];   % Add to top of stack
    else
        stacks(key) = [id];                % New stack at this position
    end

    stack_ids = stacks(key);               % Get updated stack at this location

    % Hide all blocks in stack (only top will be shown)
    for j = 1:length(stack_ids)
        set(blocks(stack_ids(j)).handle, 'Visible', 'off');
    end

    % Show placed block and bring to front
    set(blocks(id).handle, 'Position', [newPos, 10, 10]);
    set(blocks(id).handle, 'FaceColor', blocks(id).originalColor);
    set(blocks(id).handle, 'Visible', 'on');
    uistack(blocks(id).handle, 'top');
    uistack(gazeCursor, 'top');
    uistack(rawGaze, 'top');

    % Hide floating block (no longer holding)
    set(floatingBlock, 'Visible', 'off');
    gripperClosed = false;
    pause(0.5);  % Simulate release delay

    % Display block stack info in console
    block_list = sprintf('Block %d, ', stack_ids);
    block_list = block_list(1:end-2);
    fprintf('Stack at [%d, %d]: [%s]\n', newPos(1), newPos(2), block_list);
end

function key = posKey(pos)
    % Creates a string key from a position for use in hash map
    key = sprintf('%d_%d', round(pos(1)), round(pos(2)));
end

function detectedObject = simulateObjectDetection(blockId, blocks, blockSize)
    % Simulates object detection output based on fixated block
    % Returns a structured object similar to Roboflow detection

    if blockId == -1
        detectedObject = [];
        return;
    end

    block = blocks(blockId);
    pos = block.position;
    width = blockSize(1);
    height = blockSize(2);
    centerX = pos(1) + width/2;
    centerY = pos(2) + height/2;

    % Display detection details in console
    fprintf("Detected 'block' at (x: %.1f, y: %.1f) with size (w: %d, h: %d)\n", ...
            centerX, centerY, width, height);
    fprintf("Fixation is on 'block'!\n");

    % Return object with fields similar to Roboflow detection format
    detectedObject = struct( ...
        'class', 'block', ...
        'x', centerX, ...
        'y', centerY, ...
        'width', width, ...
        'height', height ...
    );
end
