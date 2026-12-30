function export_beck_series(source, output)
% Flatten the public Figshare v1 MATLAB table for scipy.io.loadmat.
t = load(source, 'tab');
names = {'Subject','Trial','step','exo','time','LVDT_X','Velocity_X','COP_X','COMVelo_X','COMPos_X','COMPosminusLVDT_X'};
data = table2struct(t.tab(:,names),'ToScalar',true);
save(output, '-struct', 'data', '-v7');
end
