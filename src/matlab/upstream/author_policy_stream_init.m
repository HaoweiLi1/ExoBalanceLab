function author_policy_stream_init(path,grid,tau,pendulum,initial,target)
% Preallocate an on-disk v7.3 history; retain SI axes and source-law identity.
theta_rad = grid.vs{1}(:);
velocity_rad_s = grid.vs{2}(:)/pendulum.vscale;
human_torque_nm = grid.vs{3}(:)/pendulum.tauscale;
time_to_go_s = tau(:)*pendulum.omega;
contract.model = 'author-paper';
contract.assistance_law = 'paper-gc-exact-v2';
contract.torque_boundary = 'admissible-rate-v1';
contract.target = target;
contract.exo = struct('Kp',pendulum.Kp,'Kd',pendulum.Kd, ...
    'muGrav',pendulum.muGrav,'motorLim',pendulum.motorLim);
contract.profile = struct('mass_kg',pendulum.m+pendulum.mf,'height_m',pendulum.l/0.575, ...
    'torque_min_nm',pendulum.torqueMin,'torque_max_nm',pendulum.torqueMax, ...
    'rate_min_nm_s',pendulum.uMin,'rate_max_nm_s',pendulum.uMax, ...
    'damping_nm_s',pendulum.bFric,'friction',1,'gravity_m_s2',pendulum.g);
contract_json = jsonencode(contract);
save(path,'theta_rad','velocity_rad_s','human_torque_nm','time_to_go_s','contract_json','-v7.3');
% Store each time slice in separate HDF5 chunks. matfile's automatic
% preallocation can span the whole time axis, rewriting earlier frames
% for every streamed output on a 225^3 grid.
spatial = reshape(grid.N,1,[]);
h5create(path,'/value',[spatial numel(tau)], ...
    'ChunkSize',[min(spatial,[225 16 32]) 1],'FillValue',NaN);
h5writeatt(path,'/value','MATLAB_class','double');
output = matfile(path,'Writable',true);
output.value(:,:,:,1) = initial;
end
