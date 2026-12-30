function summary = resume_author_baseline(author_root,dependency_root,output_dir)
% Continue a stopped baseline from its last fully written output slice.
% helperOC's existing warm-start path preserves the original time vector.
arguments
    author_root (1,1) string
    dependency_root (1,1) string
    output_dir (1,1) string
end
assert(~isfile(fullfile(output_dir,'summary.json')),'This solve is already complete.');
summary = jsondecode(fileread(fullfile(output_dir,'baseline_config.json')));
progress = jsondecode(fileread(fullfile(output_dir,'progress.json')));
staged = fullfile(output_dir,'source');
addpath(genpath(fullfile(dependency_root,'helperOC')));
addpath(genpath(fullfile(dependency_root,'ToolboxLS','ToolboxLS','Kernel')));
addpath(fullfile(author_root,'Models','ModelUtils'));
addpath(staged);
policy_path = fullfile(output_dir,'policy.mat');
saved = matfile(policy_path);
times = saved.time_to_go_s;
assert(progress.total_slices==numel(times));
assert(progress.completed_slices>=1 && progress.completed_slices<=numel(times));
last_value = saved.value(:,:,:,progress.completed_slices);
assert(all(isfinite(last_value),'all'),'Last completed slice is not readable.');
clear last_value saved;

% Retain the staged scientific setup. Only replace initialization with a warm
% start; the explicit 'none' method never reuses data0 as a target/tube clamp.
code = fileread(fullfile(staged,'author_baseline_entry.m'));
% Archive the original entry unchanged; resolve only its two data paths in the
% generated execution entry so a different checkout directory can resume it.
code = regexprep(code,"(?m)^model = [^\r\n]*", ...
    "model = '"+replace(fullfile(output_dir,'source_model.mat'),"'","''")+"';");
code = regexprep(code,"(?m)^problemParams = [^\r\n]*", ...
    "problemParams = '"+replace(fullfile(output_dir,'source_target.mat'),"'","''")+"';");
assert(contains(code,"HJIPDE_solve(data0, tau, schemeData, 'none', HJIextraArgs)"));
code = strrep(code,'author_baseline_entry(policy_path,started)', ...
    'author_baseline_resume_entry(policy_path,started)');
initialization = 'author_policy_stream_init(policy_path,g,tau,dPend,data0,TS);';
assert(count(code,initialization)==1);
warm = sprintf([ ...
    'previous = matfile(policy_path);\n' ...
    'assert(isequal(previous.time_to_go_s,tau(:)*dPend.omega));\n' ...
    'if %d>1\n' ...
    '    data0 = cat(4,data0,previous.value(:,:,:, %d));\n' ...
    '    HJIextraArgs.istart = %d;\n' ...
    'end\n'],progress.completed_slices,progress.completed_slices,progress.completed_slices+1);
code = strrep(code,initialization,warm);
code = strrep(code,"'started',started)",sprintf("'started',started,'wall_offset_s',%.17g)",progress.wall_s));
file = fopen(fullfile(staged,'author_baseline_resume_entry.m'),'w');
fprintf(file,'%s',code); fclose(file);
copyfile(fullfile(fileparts(mfilename('fullpath')),'author_policy_stream.m'), ...
    fullfile(staged,'author_policy_stream.m'));
record = struct('resumed_from_slice',progress.completed_slices, ...
    'resumed_from_time_s',times(progress.completed_slices),'previous_wall_s',progress.wall_s, ...
    'started_utc',char(datetime('now','TimeZone','UTC','Format','yyyy-MM-dd HH:mm:ss')));
file = fopen(fullfile(output_dir,'resume.json'),'w');
fprintf(file,'%s\n',jsonencode(record,PrettyPrint=true)); fclose(file);
fprintf('RESUME slice %d/%d, physical time %.17g s\n', ...
    progress.completed_slices,progress.total_slices,record.resumed_from_time_s);
started = tic;
% The optional CUDA operator caches the current grid and dynamics.
clear termLaxFriedrichs spatial_mex
[grid,value,tau,pendulum,target] = author_baseline_resume_entry(policy_path,started);
parameters = struct('path',policy_path,'started',started,'wall_offset_s',progress.wall_s);
author_policy_stream(struct(),numel(tau)+1,tau,value,[],parameters);
summary.state = 'completed';
summary.wall_s = progress.wall_s+toc(started);
summary.resolution = grid.N;
summary.duration_s = tau(end)*pendulum.omega;
summary.time_slices = numel(tau);
summary.target = target;
summary.final_inside_nodes = nnz(value<=0);
summary.value_min = min(value,[],'all');
summary.value_max = max(value,[],'all');
summary.resume = record;
file = fopen(fullfile(output_dir,'summary.json'),'w');
fprintf(file,'%s\n',jsonencode(summary,PrettyPrint=true)); fclose(file);
end
