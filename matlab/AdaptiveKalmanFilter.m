classdef AdaptiveKalmanFilter
    properties
        kf
        prev_filtered_x
        prev_filtered_y
    end
    
    methods
        function obj = AdaptiveKalmanFilter()
            obj.kf = struct();
            obj.kf.state = zeros(4, 1);             % [x; y; vx; vy]
            obj.kf.P = eye(4) * 1e-3;                % Initial error covariance
            obj.kf.A = [1 0 1 0; 0 1 0 1; 0 0 1 0; 0 0 0 1]; % Transition matrix
            obj.kf.H = [1 0 0 0; 0 1 0 0];           % Measurement matrix
            obj.kf.Q = eye(4) * 1e-4;                % Process noise (adaptive)
            obj.kf.R = eye(2) * 1e+0;                % Measurement noise
            obj.prev_filtered_x = [];
            obj.prev_filtered_y = [];
        end

        function obj = adapt_noise(obj, x, y)
            if isempty(obj.prev_filtered_x)
                obj.prev_filtered_x = x;
                obj.prev_filtered_y = y;
                return;
            end

            dist = sqrt((x - obj.prev_filtered_x)^2 + (y - obj.prev_filtered_y)^2);

            if dist < 2.5
                dynamic_noise = 1e-5;
            else
                dynamic_noise = min(max(dist * 2, 1e-4), 5e-2);
            end

            obj.kf.Q = eye(4) * dynamic_noise;
            obj.prev_filtered_x = x;
            obj.prev_filtered_y = y;
        end

        function obj = predict(obj)
            obj.kf.state = obj.kf.A * obj.kf.state;
            obj.kf.P = obj.kf.A * obj.kf.P * obj.kf.A' + obj.kf.Q;
        end

        function [obj, filtered_x, filtered_y] = correct(obj, x, y)
            z = [x; y];
            y_err = z - obj.kf.H * obj.kf.state;
            S = obj.kf.H * obj.kf.P * obj.kf.H' + obj.kf.R;
            K = obj.kf.P * obj.kf.H' / S;
            obj.kf.state = obj.kf.state + K * y_err;
            obj.kf.P = (eye(4) - K * obj.kf.H) * obj.kf.P;
            filtered_x = obj.kf.state(1);
            filtered_y = obj.kf.state(2);
        end
    end
end
