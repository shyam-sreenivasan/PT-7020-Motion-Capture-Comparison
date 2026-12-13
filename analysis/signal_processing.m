clear; clc; close all;

%settings
folder = "Group Data";
out_folder = fullfile(folder, "results");
trials = ["elbowflexion_slowmo_trial1", "elbowflexion_slowmo_trial2", "elbowflexion_slowmo_trial3", ...
    "elbowflexion_slowmo_trial4", "elbowflexion_slowmo_trial5", ...
    "elbowflexion_fastmo_trial1", "elbowflexion_fastmo_trial2", "elbowflexion_fastmo_trial3", ...
    "elbowflexion_fastmo_trial4", "elbowflexion_fastmo_trial5", ...
    "elbowflexion_stationary_offset0", "elbowflexion_stationary_offset45", ...
    "elbowflexion_stationary_offset90", "elbowflexion_stationary_offset135"];
systems = ["aruco", "markerless", "optitrack"];
fs = 60;
avg_window = 5;
move_thresh_deg = 5;
still_time_s = 2;
upper_arm_mm = 320;

%cutoff in Hz for each movement speed, chosen from the fft of that movement
%all three systems use the same cutoff so the comparison stays fair
cutoff_slow = 6;
cutoff_fast = 6;
cutoff_static = 6;

%aruco green, markerless orange, optitrack blue
colors = [0.42 0.71 0.25; 0.90 0.55 0.10; 0.18 0.46 0.71];

if ~exist(out_folder, "dir")
    mkdir(out_folder);
end

all_rows = table();

for k = 1:numel(trials)

    %trial names look like motion_speed_trial
    name = trials(k);
    parts = split(name, "_");
    motion = parts(1);
    speed = parts(2);
    trial = parts(3);

    if speed == "slowmo"
        cutoff_hz = cutoff_slow;
    elseif speed == "fastmo"
        cutoff_hz = cutoff_fast;
    else
        cutoff_hz = cutoff_static;
    end

    %2nd order butterworth low pass
    [b, a] = butter(2, cutoff_hz/(fs/2), "low");

    %elbow trials use the elbow angle, shoulder trials use the shoulder angle
    if motion == "shoulderabduction"
        angle_col = "shoulder_angle_deg";
    else
        angle_col = "elbow_angle_deg";
    end

    %read the three files
    for sys = systems

        data.(sys) = readtable(fullfile(folder, motion + "_" + speed + "_" + sys + "_" + trial + ".csv"));

        tracking_pct.(sys) = 100 * mean(data.(sys).tracking_valid);

    end

    %aruco and markerless come from the same video but can be trimmed differently
    %keep only the video frames both have so their rows line up
    [~, in_aruco, in_markerless] = intersect(data.aruco.frame, data.markerless.frame);
    data.aruco = data.aruco(in_aruco, :);
    data.markerless = data.markerless(in_markerless, :);

    %sync
    %optitrack is shifted so its movement starts at the same time as the video
    t = data.aruco.timestamp_s;
    opti_t = data.optitrack.timestamp_s;
    aruco_angle = data.aruco.(angle_col);
    opti_angle = data.optitrack.(angle_col);
    n_still = round(still_time_s * fs);

    opti_shift_s = 0;

    %static trials have no movement to line up, so they are not shifted
    if max(aruco_angle) - min(aruco_angle) > 20

        %where the arm rests at the start and at the end of the trial
        aruco_rest_start = mean(aruco_angle(1:n_still), "omitnan");
        aruco_rest_end = mean(aruco_angle(end - n_still + 1:end), "omitnan");
        opti_rest_start = mean(opti_angle(1:n_still), "omitnan");
        opti_rest_end = mean(opti_angle(end - n_still + 1:end), "omitnan");

        %movement starts on the first frame more than move_thresh_deg away from rest
        aruco_start = t(find(abs(aruco_angle - aruco_rest_start) > move_thresh_deg, 1));
        opti_start = opti_t(find(abs(opti_angle - opti_rest_start) > move_thresh_deg, 1));

        %movement ends on the last frame away from rest, only used to check the shift
        aruco_end = t(find(abs(aruco_angle - aruco_rest_end) > move_thresh_deg, 1, "last"));
        opti_end = opti_t(find(abs(opti_angle - opti_rest_end) > move_thresh_deg, 1, "last"));

        opti_shift_s = opti_start - aruco_start;

        fprintf("%s: optitrack shifted %.3f s, end of movement gives %.3f s\n", name, opti_shift_s, opti_end - aruco_end);

    end

    %put optitrack on the video timestamps and keep only the time both cover
    overlap = t >= opti_t(1) - opti_shift_s & t <= opti_t(end) - opti_shift_s;
    t = t(overlap);

    opti = table();

    for col = string(data.optitrack.Properties.VariableNames)
        opti.(col) = interp1(opti_t - opti_shift_s, data.optitrack.(col), t);
    end

    data.optitrack = opti;
    data.aruco = data.aruco(overlap, :);
    data.markerless = data.markerless(overlap, :);

    %the arm is still for the first few seconds of every trial before the movement starts
    still_frames = t <= t(1) + still_time_s;

    %smoothing and filtering
    %aruco and optitrack get a moving average then the butterworth
    %markerless only gets the butterworth since mediapipe already smooths it
    for sys = systems

        angle_raw.(sys) = data.(sys).(angle_col);
        angle_avg.(sys) = moving_avg(angle_raw.(sys), avg_window);
        angle_butter.(sys) = butter_filter(angle_raw.(sys), b, a);

        if sys == "markerless"
            angle_final.(sys) = angle_butter.(sys);
        else
            angle_final.(sys) = butter_filter(angle_avg.(sys), b, a);
        end

    end

    %video positions are in pixels, convert to mm with the measured upper arm length on the still aruco frames
    arm_px = hypot(data.aruco.elbow_x - data.aruco.shoulder_x, data.aruco.elbow_y - data.aruco.shoulder_y);
    mm_per_px = upper_arm_mm / median(arm_px(still_frames));

    %features, each system against optitrack
    opti_final = angle_final.optitrack;
    opti_vel = gradient(opti_final, t);

    for sys = systems

        sys_angle = angle_final.(sys);
        angle_err = sys_angle - opti_final;
        vel = gradient(sys_angle, t);

        row = struct();
        row.trial = name;
        row.condition = speed;
        row.system = sys;

        %error with the starting offset left in, positive means higher than optitrack
        row.bias = mean(angle_err, "omitnan");
        row.rmse = sqrt(mean(angle_err.^2, "omitnan"));

        %error after taking out the offset while the arm is still at the start
        row.start_offset = mean(angle_err(still_frames), "omitnan");
        row.rmse_no_offset = sqrt(mean((angle_err - row.start_offset).^2, "omitnan"));

        %range of motion is the peak to peak of the angle
        row.rom = max(sys_angle) - min(sys_angle);
        row.rom_error = row.rom - (max(opti_final) - min(opti_final));
        row.peak = max(sys_angle);

        row.vel_rmse = sqrt(mean((vel - opti_vel).^2, "omitnan"));
        row.peak_vel = max(abs(vel));

        %the same results on the raw signals, to see what smoothing and filtering change
        raw_err = angle_raw.(sys) - angle_raw.optitrack;
        raw_vel = gradient(angle_raw.(sys), t);

        row.rmse_raw = sqrt(mean(raw_err.^2, "omitnan"));
        row.rmse_no_offset_raw = sqrt(mean((raw_err - mean(raw_err(still_frames), "omitnan")).^2, "omitnan"));
        row.rom_raw = max(angle_raw.(sys)) - min(angle_raw.(sys));
        row.vel_rmse_raw = sqrt(mean((raw_vel - gradient(angle_raw.optitrack, t)).^2, "omitnan"));
        row.peak_vel_raw = max(abs(raw_vel));

        %jitter is the spread of the angle while the arm is still, after each step
        row.jitter_raw = std(angle_raw.(sys)(still_frames), "omitnan");
        row.jitter_avg = std(angle_avg.(sys)(still_frames), "omitnan");
        row.jitter_butter = std(angle_butter.(sys)(still_frames), "omitnan");
        row.jitter_final = std(sys_angle(still_frames), "omitnan");

        %markerless gets no moving average
        if sys == "markerless"
            row.jitter_avg = NaN;
        end

        row.tracking_pct = tracking_pct.(sys);

        %joint position error in mm, the shoulder is left out since every system puts its own shoulder at 0
        if sys == "optitrack"

            row.elbow_error_mm = 0;
            row.wrist_error_mm = 0;

        else

            elbow_dist = hypot(data.(sys).elbow_x * mm_per_px - data.optitrack.elbow_x_mm, ...
                               data.(sys).elbow_y * mm_per_px - data.optitrack.elbow_y_mm);
            wrist_dist = hypot(data.(sys).wrist_x * mm_per_px - data.optitrack.wrist_x_mm, ...
                               data.(sys).wrist_y * mm_per_px - data.optitrack.wrist_y_mm);

            row.elbow_error_mm = mean(elbow_dist, "omitnan");
            row.wrist_error_mm = mean(wrist_dist, "omitnan");

        end

        all_rows = [all_rows; struct2table(row)];

    end

    %plots
    fig = figure("Position", [100 100 1200 800]);

    %filtered angle from all three systems
    subplot(2, 2, 1);
    hold on;

    for i = 1:3
        plot(t, angle_final.(systems(i)), "Color", colors(i, :), "LineWidth", 1.2);
    end

    xlabel("Time (s)");
    ylabel("Angle (deg)");
    title("Filtered angle, all three systems");
    legend(systems, "Location", "best");
    grid on;

    %fft of the raw angle, used to pick the cutoff
    subplot(2, 2, 2);

    for i = 1:3

        [freq, spec_power] = power_spectrum(angle_raw.(systems(i)), fs);
        semilogy(freq, spec_power, "Color", colors(i, :), "LineWidth", 1);
        hold on;

    end

    xline(cutoff_hz, "k--", "cutoff");
    xlim([0 15]);
    ylim([1e-4 1e8]);
    xlabel("Frequency (Hz)");
    ylabel("Power");
    title("FFT of the raw angle");
    legend(systems, "Location", "best");
    grid on;

    %zoom in on the still start to compare the moving average and the butterworth
    subplot(2, 2, 3);
    zoom_frames = t <= t(1) + 3;

    plot(t(zoom_frames), angle_raw.aruco(zoom_frames), "Color", [0.6 0.6 0.6]);
    hold on;
    plot(t(zoom_frames), angle_avg.aruco(zoom_frames), "Color", [0.90 0.55 0.10], "LineWidth", 1.2);
    plot(t(zoom_frames), angle_butter.aruco(zoom_frames), "b", "LineWidth", 1.2);
    plot(t(zoom_frames), angle_final.aruco(zoom_frames), "r", "LineWidth", 1.2);

    xlabel("Time (s)");
    ylabel("Angle (deg)");
    title("ArUco while still: moving average vs butterworth");
    legend("raw", "moving average only", "butterworth only", "moving average then butterworth", "Location", "best");
    grid on;

    %angular velocity from the filtered angle
    subplot(2, 2, 4);
    hold on;

    for i = 1:3
        plot(t, gradient(angle_final.(systems(i)), t), "Color", colors(i, :), "LineWidth", 1);
    end

    xlabel("Time (s)");
    ylabel("Angular velocity (deg/s)");
    title("Angular velocity");
    legend(systems, "Location", "best");
    grid on;

    sgtitle(strrep(name, "_", " "));
    exportgraphics(fig, fullfile(out_folder, name + ".png"), "Resolution", 150);

end

writetable(all_rows, fullfile(out_folder, "results.csv"));
disp(all_rows);

%mean and standard deviation of every result for each condition and system
summary = groupsummary(all_rows, ["condition", "system"], ["mean", "std"], vartype("numeric"));
writetable(summary, fullfile(out_folder, "summary.csv"));
disp(summary);


function y = moving_avg(x, window)

    %centered moving average
    y = movmean(x, window, "omitnan");
    y(isnan(x)) = NaN;

end


function y = butter_filter(x, b, a)

    %filtfilt runs the filter forwards and backwards so there is no lag
    %gaps are filled so it can run, then put back as gaps
    gaps = isnan(x);
    y = filtfilt(b, a, fillmissing(x, "linear"));
    y(gaps) = NaN;

end


function [freq, spec_power] = power_spectrum(x, fs)

    %mean taken out so the 0 Hz spike does not hide the rest of the spectrum
    x = fillmissing(x, "linear");
    x = x - mean(x);

    n = numel(x);
    spec_power = abs(fft(x)).^2 / n;

    half = 1:floor(n/2) + 1;
    spec_power = spec_power(half);
    freq = (half - 1)' * fs / n;

end
