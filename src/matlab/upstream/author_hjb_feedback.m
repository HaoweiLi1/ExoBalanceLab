function [result,device_torque,domain_index,requested_rate] = author_hjb_feedback(query,policy_path,author_root,dependency_root,peer_policy_path,gradient_method,control_dt,lookup,torque_mode,frame_stride)
% Query source feedback with an explicit, case-independent overlap priority.
% Each policy caches two gradient slices; no extrapolation or substitute control.
persistent records pendulum control_period_s lookup_order bounded_feedback lookup_mode forward_index
if nargin >= 4
    if nargin < 10, frame_stride = 1; end
    assert(frame_stride>=1 && frame_stride==floor(frame_stride));
    if nargin < 9, torque_mode = 'bounded'; end
    assert(ismember(string(torque_mode),["bounded","source"]));
    bounded_feedback = strcmp(torque_mode,'bounded');
    if nargin < 8, lookup = 'primary'; end
    assert(ismember(string(lookup),["primary","forward","forward_on_entry"]));
    lookup_mode = lookup;
    if nargin < 7, control_dt = 0; end
    control_period_s = control_dt;
    if nargin < 6, gradient_method = 'central'; end
    assert(ismember(string(gradient_method),["central","eno3","linear_value","toolbox","central_contact"]));
    addpath(genpath(fullfile(dependency_root,'helperOC')));
    addpath(fullfile(author_root,'Models','ModelUtils'));
    addpath(fullfile(author_root,'Dynamics','DynUtils'));
    addpath(fullfile(fileparts(policy_path),'source'));
    model = load(fullfile(fileparts(policy_path),'source_model.mat'),'model');
    target = load(fullfile(fileparts(policy_path),'source_target.mat'),'problemParams');
    pendulum = LiftedInvPendExo([pi/2;0;0],model.model,target.problemParams);
    paths = {policy_path};
    if nargin >= 5 && strlength(peer_policy_path)>0
        paths{2} = peer_policy_path;
    end
    records = cell(1,numel(paths));
    lookup_order = 1:numel(paths);
    forward_index = 0;
    for index=1:numel(paths)
        summary = jsondecode(fileread(fullfile(fileparts(paths{index}),'summary.json')));
        if strcmp(summary.direction,'forward'), forward_index = index; end
        if strcmp(lookup,'forward') && strcmp(summary.direction,'forward')
            lookup_order = [index,setdiff(1:numel(paths),index,'stable')];
        end
        data = load(paths{index},'theta_rad','velocity_rad_s','human_torque_nm','time_to_go_s','contract_json');
        record.axes = {data.theta_rad(:),data.velocity_rad_s(:),data.human_torque_nm(:),data.time_to_go_s(:)};
        record.frame_indices = 1:frame_stride:numel(record.axes{4});
        assert(numel(record.frame_indices)>=2 && record.frame_indices(end)==numel(record.axes{4}), ...
            'Frame decimation must retain both endpoints and the unchanged horizon.');
        record.axes{4} = record.axes{4}(record.frame_indices);
        record.source = matfile(paths{index});
        record.cached_indices = [0,0];
        record.interpolants = cell(1,2);
        record.lower = cellfun(@(axis) axis(1),record.axes);
        record.upper = cellfun(@(axis) axis(end),record.axes);
        record.contract = data.contract_json;
        identity = jsondecode(record.contract);
        diagnostic = isfield(summary,'baseline_options');
        if diagnostic
            assert(strcmp(identity.assistance_law,'author-baseline-diagnostic') && ...
                ismember(string(identity.torque_boundary),["author-original","admissible-rate-v1"]));
        else
            assert(strcmp(identity.torque_boundary,'admissible-rate-v1'));
            assert(strcmp(identity.assistance_law,'paper-gc-exact-v2'));
        end
        assert(isequal(identity.target,target.problemParams.targetSets), ...
            'Policy law/target does not match this runtime and source_target.mat.');
        record.gradient_method = gradient_method;
        if strcmp(gradient_method,'eno3') || strcmp(gradient_method,'toolbox')
            addpath(genpath(fullfile(dependency_root,'ToolboxLS','ToolboxLS','Kernel')));
            scale = [1;1;1];
            if strcmp(gradient_method,'toolbox'), scale = [1;pendulum.vscale;pendulum.tauscale]; end
            record.grid = createGrid(record.lower(1:3)'.*scale,record.upper(1:3)'.*scale, ...
                cellfun(@numel,record.axes(1:3))');
        end
        records{index} = record;
    end
    if numel(records)==2
        assert(strcmp(records{1}.contract,records{2}.contract) && ...
            isequal(records{1}.axes{4},records{2}.axes{4}), ...
            'Opposite-direction policies must have the same model and horizon.');
    end
    result = []; device_torque = []; domain_index = 0; requested_rate = [];
    return
end
if abs(query(4)-records{1}.upper(4)) < 1e-12
    query(4) = records{1}.upper(4);
end
% Freeze the chart priority from initial coverage, then use ordinary coverage
% fallback. Starting in overlap retains the original primary chart. No case ID.
if strcmp(lookup_mode,'forward_on_entry') && query(4)==records{1}.upper(4)
    lookup_order = 1:numel(records);
    if forward_index>0 && ...
            ~all(query>=records{forward_index}.lower & query<=records{forward_index}.upper)
        lookup_order = [forward_index,setdiff(lookup_order,forward_index,'stable')];
    end
end
domain_index = 0;
for index=lookup_order
    if all(query>=records{index}.lower & query<=records{index}.upper)
        domain_index = index;
        break
    end
end
if domain_index == 0
    error('ExoBalance:PolicyDomain','State/time outside exported domains: %s',mat2str(query,12));
end
record = records{domain_index};
axes = record.axes;
lo = find(axes{4}<=query(4),1,'last');
lo = min(lo,numel(axes{4})-1);
needed = [lo,lo+1];
for index = needed
    if ~ismember(index,record.cached_indices)
        slot = find(~ismember(record.cached_indices,needed),1);
        value = record.source.value(:,:,:,record.frame_indices(index));
        torque = axes{3};
        if strcmp(record.gradient_method,'linear_value')
            derivative = value; % Differentiate the interpolant below, within its torque cell.
        elseif strcmp(record.gradient_method,'toolbox')
            gradient = computeGradients(record.grid,value,[false;false;true]);
            derivative = gradient{3}*pendulum.tauscale;
        elseif strcmp(record.gradient_method,'eno3')
            [left_derivative,right_derivative] = upwindFirstENO3(record.grid,value,3);
            derivative = (left_derivative+right_derivative)/2;
        else
            derivative = zeros(size(value));
            derivative(:,:,1) = (value(:,:,2)-value(:,:,1))/(torque(2)-torque(1));
            derivative(:,:,end) = (value(:,:,end)-value(:,:,end-1))/(torque(end)-torque(end-1));
            derivative(:,:,2:end-1) = (value(:,:,3:end)-value(:,:,1:end-2)) ...
                ./reshape(torque(3:end)-torque(1:end-2),1,1,[]);
        end
        record.interpolants{slot} = griddedInterpolant(axes(1:3),derivative,'linear','none');
        record.cached_indices(slot) = index;
    end
end
records{domain_index} = record;
weight = (query(4)-axes{4}(lo))/(axes{4}(lo+1)-axes{4}(lo));
left = record.interpolants{find(record.cached_indices==lo,1)};
right = record.interpolants{find(record.cached_indices==lo+1,1)};
if strcmp(record.gradient_method,'linear_value')
    k = min(find(axes{3}<=query(3),1,'last'),numel(axes{3})-1);
    low = axes{3}(k); high = axes{3}(k+1);
    derivative = ((1-weight)*(left(query(1),query(2),high)-left(query(1),query(2),low)) ...
        +weight*(right(query(1),query(2),high)-right(query(1),query(2),low)))/(high-low);
else
    derivative = (1-weight)*left(query(1),query(2),query(3)) ...
        + weight*right(query(1),query(2),query(3));
end
requested_rate = pendulum.optCtrl(0,[],[0;0;derivative],'min',[])/pendulum.rtdscale;
result = requested_rate;
if bounded_feedback
    result = author_bounded_rate(requested_rate,query(3),pendulum.torqueMin,pendulum.torqueMax,control_period_s);
end
if strcmp(record.gradient_method,'central_contact')
    interval=author_contact_interval(query(1:3),control_period_s,pendulum);
    lower=max(pendulum.uMin,(interval(1)-query(3))/control_period_s);
    upper=min(pendulum.uMax,(interval(end)-query(3))/control_period_s);
    next_torque=query(3)+control_period_s*result;
    if next_torque<interval(1), result=lower;
    elseif next_torque>interval(end), result=upper; end
end
x = [query(1);query(2)*pendulum.vscale;query(3)*pendulum.tauscale];
dx = pendulum.dynamics(0,x,0,[]);
acceleration = dx(2)/(pendulum.omega*pendulum.vscale);
device_torque = pendulum.m*pendulum.l^2*acceleration ...
    +pendulum.m*pendulum.g*pendulum.l*cos(query(1))+pendulum.bFric*query(2)-query(3);
end
