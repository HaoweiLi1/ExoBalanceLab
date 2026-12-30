function scheme = store_hjb_slice(scheme,index,tau,value,~,output)
% Store the preceding complete helperOC layer, in increasing time-to-go order.
layer = index-1;
assert(all(isfinite(value),'all'),'Nonfinite HJB value at layer %d.',layer);
if output.policy
    output.history.value(:,:,:,layer) = value;
end
time_s = tau(layer)*output.scale_s;
if layer == numel(tau) || abs(time_s-output.projection_s) <= 1e-12
    theta_rad = output.theta_rad;
    velocity_rad_s = output.velocity_rad_s;
    human_torque_nm = output.human_torque_nm;
    projected_value = min(value,[],3);
    name = 'projection.mat';
    if layer < numel(tau)
        name = 'intermediate.mat';
    end
    save(fullfile(output.folder,name),'theta_rad','velocity_rad_s','human_torque_nm', ...
        'projected_value','time_s','-v7');
end
fprintf('Layer %d/%d, %.2f s remaining horizon, wall %.1f s\n', ...
    layer,numel(tau),time_s,toc(output.started));
end
