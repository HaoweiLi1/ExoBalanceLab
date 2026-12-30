function summary = solve_hjb(author_root, dependency_root, output_dir, options)
%SOLVE_HJB Nominal source or reconciled GC/PD HJB with C1/C3-C5.
% Legacy defaults retain stored nominal targets and recompute assisted boxes.
% Recomputed targets support explicit MT/MRTD changes; frozen targets support paired runs.
arguments
    author_root (1,1) string
    dependency_root (1,1) string
    output_dir (1,1) string
    options.profile (1,1) string {mustBeMember(options.profile,["YF","OF","YM","OM","wOF"])} = "OF"
    options.exo (1,1) string {mustBeMember(options.exo,["none","gc","pd"])} = "none"
    options.direction (1,1) string {mustBeMember(options.direction,["forward","backward"])} = "forward"
    options.resolution (3,1) double {mustBeInteger,mustBePositive} = [51;269;51]
    options.duration_s (1,1) double {mustBePositive,mustBeFinite} = 1.4
    options.output_step_s (1,1) double {mustBePositive,mustBeFinite} = 0.01
    options.velocity_buffer_rad_s (1,1) double {mustBePositive,mustBeFinite} = 0.5
    options.quiet (1,1) logical = false
    options.align_zero (1,1) logical = false
    options.torque_grid (1,1) logical = false
    options.stream (1,1) string {mustBeMember(options.stream,["off","policy","area"])} = "off"
    options.projection_s (1,1) double = NaN
    options.frozen_target_file (1,1) string = ""
    options.method (1,1) string {mustBeMember(options.method,["none","minVWithV0"])} = "none"
    options.mt_scale (1,1) double {mustBePositive,mustBeFinite} = 1
    options.mrtd_scale (1,1) double {mustBePositive,mustBeFinite} = 1
    options.target_definition (1,1) string {mustBeMember(options.target_definition, ...
        ["legacy","recomputed"])} = "legacy"
end
assert(options.mt_scale<=1 && options.mrtd_scale<=1,'Strength scales must not exceed one.');
assert(~options.torque_grid || (~options.align_zero && options.target_definition=="recomputed"), ...
    'A fixed torque grid requires the platform plant and unextended axes.');
assert(options.target_definition~="legacy" || ...
    (options.mt_scale==1 && options.mrtd_scale==1), ...
    'Legacy stored targets are only defined at nominal strength; select an explicit target definition.');
assert(options.frozen_target_file=="" || options.target_definition~="legacy", ...
    'A frozen target requires an explicit target definition; legacy would ignore the file.');
assert(~isfolder(output_dir) && ~isfile(output_dir), 'Refusing to overwrite an HJB run.');
assert(all(options.resolution >= 3), 'Each grid dimension needs at least three points.');
addpath(genpath(fullfile(dependency_root, 'helperOC')));
addpath(genpath(fullfile(dependency_root, 'ToolboxLS', 'ToolboxLS', 'Kernel')));
addpath(fullfile(author_root, 'Dynamics', 'DynUtils'));
addpath(fullfile(author_root, 'Models', 'ModelUtils'));
model_file = fullfile(author_root, 'Models', options.profile + "_model.mat");
target_file = fullfile(author_root, 'TargetSets', 'computedSets', ...
    "Params_" + options.profile + "_noExo_100_pctMT_100_pctRTD.mat");
model_data = load(model_file, 'model');
if options.exo ~= "none" || options.target_definition ~= "legacy"
    addpath(genpath(fullfile(dependency_root,'YALMIP')));
    addpath(genpath(fullfile(dependency_root,'sedumi')));
end
% MATLAB discovers the external dynamics/optCtrl methods only in an @ folder.
% Stage unchanged source into the run, leaving the authors' checkout untouched.
mkdir(output_dir);
class_root = fullfile(output_dir,'source');
mkdir(class_root);
copyfile(fullfile(author_root,'Dynamics','LiftedInvPendExo'), ...
    fullfile(class_root,'@LiftedInvPendExo'));
addpath(class_root);
copyfile(model_file, fullfile(output_dir,'source_model.mat'));
if options.exo == "none" && options.target_definition == "legacy"
    target_data = load(target_file, 'problemParams');
    copyfile(target_file, fullfile(output_dir,'source_target.mat'));
    pendulum = LiftedInvPendExo([pi/2;0;0], model_data.model, target_data.problemParams);
    target = target_data.problemParams.targetSets;
else
    pendulum = ExoPendulum(model_data.model,options.exo,options.mt_scale,options.mrtd_scale);
    pendulum.bounded_rate = options.torque_grid;
    if options.frozen_target_file ~= ""
        frozen = load(options.frozen_target_file,'target','target_diagnostics');
        target = frozen.target;
        target_diagnostics = frozen.target_diagnostics;
        copyfile(options.frozen_target_file,fullfile(output_dir,'frozen_target.mat'));
    else
        [target,target_diagnostics] = target_boxes(pendulum);
    end
    save(fullfile(output_dir,'computed_target.mat'),'target','target_diagnostics');
end
for file_name = ["solve_hjb.m","ExoPendulum.m","target_boxes.m", ...
        "contact_constraints.m","export_hjb_policy.m","store_hjb_slice.m"]
    copyfile(fullfile(fileparts(mfilename('fullpath')),file_name),fullfile(output_dir,'source',file_name));
end
if options.direction == "forward"
    lower = [0.65;-options.velocity_buffer_rad_s*pendulum.vscale;pendulum.torqueMin*pendulum.tauscale];
    upper = [1.8;2.85*pendulum.vscale;pendulum.torqueMax*pendulum.tauscale];
else
    lower = [1.51;-2.85*pendulum.vscale;pendulum.torqueMin*pendulum.tauscale];
    upper = [2.56;options.velocity_buffer_rad_s*pendulum.vscale;pendulum.torqueMax*pendulum.tauscale];
end
resolution = options.resolution;
aligned_zero = ~options.torque_grid && (options.exo ~= "none" || options.align_zero);
if aligned_zero
    % Small quiet-standing targets require zero speed/torque to be sampled.
    % Keep uniform spacing, extending each domain by at most one cell per side.
    % C1/contact obstacles still enforce the original physical bounds.
    for axis = [2,3]
        spacing = (upper(axis)-lower(axis))/(resolution(axis)-1);
        indices = [floor(lower(axis)/spacing+1e-12),ceil(upper(axis)/spacing-1e-12)];
        lower(axis) = indices(1)*spacing;
        upper(axis) = indices(2)*spacing;
        resolution(axis) = diff(indices)+1;
    end
end
scale = [1;pendulum.vscale;pendulum.tauscale];
grid = createGrid(lower, upper, resolution);
ankle_width = [target.thetaAnkRange;target.thetaDotAnkRange*pendulum.vscale; ...
    target.torqueAnkRange*pendulum.tauscale];
toe_width = [target.thetaToeRange;target.thetaDotToeRange*pendulum.vscale; ...
    target.torqueToeRange*pendulum.tauscale];
ankle = target.ankleEq(:).*scale;
toe = target.toeEq(:).*scale;
ankle_value = shapeRectangleByCorners(grid,ankle-ankle_width,ankle+ankle_width);
toe_value = shapeRectangleByCorners(grid,toe-toe_width,toe+toe_width);
device = 0;
if options.exo ~= "none"
    device = pendulum.exoTorqueSI(grid.xs{1},grid.xs{2}/pendulum.vscale);
end
margin = contact_constraints(grid.xs,pendulum,device,options.torque_grid);
ankle_nodes = nnz(max(ankle_value,-margin)<0);
toe_nodes = nnz(max(toe_value,-margin)<0);
assert(ankle_nodes>0 && toe_nodes>0, ...
    'Grid misses a target interior; refine the grid without enlarging targets.');
initial = max(min(ankle_value,toe_value),-margin);
time_s = 0:options.output_step_s:options.duration_s;
if time_s(end) < options.duration_s
    time_s(end+1) = options.duration_s;
end
scheme.grid = grid;
scheme.dynSys = pendulum;
scheme.accuracy = 'high';
scheme.uMode = 'min';
extra.obstacleFunction = margin;
extra.quiet = options.quiet;
extra.keepLast = options.stream ~= "off";
contract.model = 'paper';
contract.exo = options.exo;
contract.profile = struct('mass_kg',pendulum.m+pendulum.mf,'height_m',pendulum.l/0.575, ...
    'torque_min_nm',pendulum.torqueMin,'torque_max_nm',pendulum.torqueMax, ...
    'rate_min_nm_s',pendulum.uMin,'rate_max_nm_s',pendulum.uMax, ...
    'damping_nm_s',pendulum.bFric,'friction',1,'gravity_m_s2',pendulum.g);
theta_rad = grid.vs{1};
velocity_rad_s = grid.vs{2}/pendulum.vscale;
summary = struct('profile',options.profile,'exo',options.exo,'direction',options.direction, ...
    'resolution',resolution,'requested_resolution',options.resolution, ...
    'duration_s',time_s(end), ...
    'output_step_s',options.output_step_s,'method',options.method, ...
    'velocity_buffer_rad_s',options.velocity_buffer_rad_s, ...
    'aligned_zero',aligned_zero,'torque_grid',options.torque_grid,'stream',options.stream, ...
    'frozen_target_file',options.frozen_target_file, ...
    'matlab_release',version('-release'),'gravity_m_s2',pendulum.g, ...
    'source_model',model_data.model,'target',target, ...
    'mt_scale',options.mt_scale,'mrtd_scale',options.mrtd_scale, ...
    'target_definition',options.target_definition,'effective_profile',contract.profile, ...
    'target_semantics','Finite-horizon terminal goal intersected with C1/C3-C5; box invariance is not asserted.', ...
    'ankle_target_nodes',ankle_nodes,'toe_target_nodes',toe_nodes, ...
    'initial_target_nodes',nnz(initial<0), ...
    'scope','Source nominal / reconciled assisted HJB; convergence and published-area agreement unverified.');
started = tic;
tau = time_s/pendulum.omega;
policy = fullfile(output_dir,'policy.mat');
if extra.keepLast
    assert(isnan(options.projection_s) || any(abs(time_s-options.projection_s)<=1e-12), ...
        'Requested projection must be an output time.');
    output = struct('folder',output_dir,'policy',options.stream=="policy", ...
        'projection_s',options.projection_s,'started',started,'scale_s',pendulum.omega, ...
        'theta_rad',theta_rad,'velocity_rad_s',velocity_rad_s, ...
        'human_torque_nm',grid.vs{3}/pendulum.tauscale);
    if output.policy
        export_hjb_policy(policy,grid,[],tau,pendulum,contract);
        output.history = matfile(policy,'Writable',true);
    end
    extra.SDModFunc = @store_hjb_slice;
    extra.SDModParams = output;
end
% The optional CUDA operator caches the current grid and dynamics.
clear termLaxFriedrichs spatial_mex
[value,tau] = HJIPDE_solve(initial,tau,scheme,char(options.method),extra);
if extra.keepLast
    store_hjb_slice(scheme,numel(tau)+1,tau,value,[],output);
else
    export_hjb_policy(policy,grid,value,tau,pendulum,contract);
    projected_value = min(value(:,:,:,end),[],3);
    save(fullfile(output_dir,'projection.mat'),'theta_rad','velocity_rad_s','projected_value','-v7');
end
summary.time_slices = numel(tau);
summary.wall_s = toc(started);
summary.duration_s = tau(end)*pendulum.omega;
summary.final_reachable_nodes = nnz(value(:,:,:,end)<=0);
summary.backend = 'MATLAB/helperOC';
summary.stage = 'solved';
file = fopen(fullfile(output_dir,'summary.json'),'w');
cleanup = onCleanup(@() fclose(file));
fprintf(file,'%s\n',jsonencode(summary,PrettyPrint=true));
end
