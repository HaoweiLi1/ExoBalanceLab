function scheme = author_policy_stream(scheme,index,tau,value,obstacles,parameters)
% helperOC's existing callback exposes the previous complete output slice.
% Return scheme unchanged: disk output never modifies the PDE or its state.
assert(all(isfinite(value),'all'),'Nonfinite author value slice.');
output = matfile(parameters.path,'Writable',true);
output.value(:,:,:,index-1) = value;
progress.completed_slices = index-1;
progress.total_slices = numel(tau);
progress.wall_s = toc(parameters.started);
if isfield(parameters,'wall_offset_s')
    progress.wall_s = progress.wall_s+parameters.wall_offset_s;
end
progress.inside_nodes = nnz(value<=0);
file = fopen(fullfile(fileparts(parameters.path),'progress.json'),'w');
fprintf(file,'%s\n',jsonencode(progress));
fclose(file);
fprintf('Saved slice %d/%d, wall %.1f s, inside %d\n', ...
    index-1,numel(tau),progress.wall_s,progress.inside_nodes);
end
