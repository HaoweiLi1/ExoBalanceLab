function author_reference(policy_path,author_root,dependency_root,states,output_file,dt,peer_policy_path,gradient_method,lookup,torque_mode,frame_stride)
% Sampled feedback on author dynamics, with the same semi-implicit time step
% and held torque convention used by the matched MuJoCo experiment.
if nargin < 7
    peer_policy_path = "";
end
if nargin < 8, gradient_method = 'central'; end
if nargin < 9, lookup = 'primary'; end
if nargin < 10, torque_mode = 'bounded'; end
if nargin < 11, frame_stride = 1; end
author_hjb_feedback([],policy_path,author_root,dependency_root,peer_policy_path,gradient_method,dt,lookup,torque_mode,frame_stride);
model = load(fullfile(fileparts(policy_path),'source_model.mat'),'model');
target = load(fullfile(fileparts(policy_path),'source_target.mat'),'problemParams');
pendulum = LiftedInvPendExo([pi/2;0;0],model.model,target.problemParams);
times = load(policy_path,'time_to_go_s');
horizon = times.time_to_go_s(end);
steps = round(horizon/dt);
time_s = (0:steps)'*dt;
state = nan(steps+1,3,size(states,1));
rate = nan(steps,size(states,1));
requested_rate = nan(steps,size(states,1));
device_torque = nan(steps,size(states,1));
policy_domain = nan(steps,size(states,1));
status = repmat("completed",size(states,1),1);
failure = strings(size(states,1),1);
for index = 1:size(states,1)
    x = states(index,:)';
    state(1,:,index) = x;
    for step = 1:steps
        try
            [u,device_torque(step,index),policy_domain(step,index),requested_rate(step,index)] = author_hjb_feedback([x',horizon-time_s(step)]);
        catch exception
            if ~ismember(string(exception.identifier),["ExoBalance:PolicyDomain","ExoBalance:ContactInfeasible"])
                rethrow(exception);
            end
            status(index) = "policy_domain_exit";
            if strcmp(exception.identifier,'ExoBalance:ContactInfeasible'), status(index)="contact_infeasible"; end
            failure(index) = exception.message;
            break
        end
        rate(step,index) = u;
        scaled = pendulum.dynamics(time_s(step)/pendulum.omega, ...
            x.*[1;pendulum.vscale;pendulum.tauscale],u*pendulum.rtdscale,[]);
        dx = scaled./[pendulum.vscale;pendulum.omega*pendulum.vscale;pendulum.rtdscale];
        % MuJoCo implicitfast treats joint damping implicitly.
        speed = x(2)+dt*dx(2)/(1+dt*pendulum.bFric/(pendulum.m*pendulum.l^2));
        x = [x(1)+dt*speed;speed;x(3)+dt*u];
        state(step+1,:,index) = x;
    end
end
status = cellstr(status);
failure = cellstr(failure);
gradient_method = char(gradient_method);
save(output_file,'time_s','state','rate','requested_rate','device_torque','policy_domain','status','failure','dt','gradient_method','lookup','torque_mode','-v7');
end
