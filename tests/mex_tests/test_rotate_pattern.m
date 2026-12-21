% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_rotate_pattern
% MEX interface test for quadriga_lib.rotate_pattern.
% Physics validation lives in the Catch2 suite (test_rotate_pattern.cpp).

%% Single-frequency tests

ant = quadriga_lib.generate_antenna('custom', [], [], [5, 20]);

out = quadriga_lib.rotate_pattern(ant, [0; 0; pi/2]);

[~,ii] = max(real(out.e_theta(:)));
[s0,s1] = ind2sub(size(real(out.e_theta)),ii);
assertEqual(s0,91);
assertEqual(s1,271);

% A positive tilt points the beam down (3GPP TR 38.901): tilt -45 degree moves it to elevation +45, +10 to -10
out = quadriga_lib.rotate_pattern(ant, [0; -pi/4; 0]);

[~,ii] = max(real(out.e_theta(:)));
[s0,s1] = ind2sub(size(real(out.e_theta)),ii);
assertEqual(s0,136);
assertEqual(s1,181);

out = quadriga_lib.rotate_pattern(ant, [0; pi/18; 0], 'nogrid');
[~,ii] = max(real(out.e_theta(:)));
[s0,~] = ind2sub(size(real(out.e_theta)),ii);
assertEqual(s0, 81);

% The rotated pattern equals interpolate_pattern with the same orientation, at the grid points
o = [0.2; 0.3; -0.4];
out = quadriga_lib.rotate_pattern(ant, o, 'nogrid');
[az, el] = meshgrid(ant.azimuth_grid, ant.elevation_grid);
[V, H] = quadriga_lib.interpolate_pattern(ant, az(:).', el(:).', 1, o, [], [], 1); % GENERIC, as rotate_pattern
assertElementsAlmostEqual( real(out.e_theta(:)), real(V(:)), 'absolute', 1e-12 );
assertElementsAlmostEqual( imag(out.e_theta(:)), imag(V(:)), 'absolute', 1e-12 );
assertElementsAlmostEqual( real(out.e_phi(:)), real(H(:)), 'absolute', 1e-12 );
assertElementsAlmostEqual( imag(out.e_phi(:)), imag(H(:)), 'absolute', 1e-12 );

v = real(ant.e_theta(91,181));
out = quadriga_lib.rotate_pattern(ant, [pi/4; 0; 0]);

assertElementsAlmostEqual( real(out.e_theta(91,181)) * sqrt(2), v, 'absolute', 1e-14 );
assertElementsAlmostEqual( real(out.e_phi(91,181)) * sqrt(2), v, 'absolute', 1e-14 );

out = quadriga_lib.rotate_pattern(ant, [pi; pi; pi]);

assertElementsAlmostEqual( real(ant.e_theta), real(out.e_theta), 'absolute', 1e-13 );

out = quadriga_lib.rotate_pattern(ant, [pi/2; 0; 0], 'pattern');

assertElementsAlmostEqual( real(out.e_theta(91,181)) , v, 'absolute', 1e-14 );
assertElementsAlmostEqual( real(ant.e_theta(92,181)) , real(out.e_theta(91,182)), 'absolute', 1e-14 );

out = quadriga_lib.rotate_pattern(ant, [pi/2; 0; 0], 'pol');

assertElementsAlmostEqual( (real(out.e_theta).^2 + real(out.e_phi).^2 - real(ant.e_theta).^2 - real(ant.e_phi).^2) , zeros(181,361), 'absolute', 1e-13 );
assertElementsAlmostEqual( real(out.e_theta(91,181)), 0, 'absolute', 1e-14 );
assertElementsAlmostEqual( real(out.e_phi(91,181)), v, 'absolute', 1e-14 );

res = 0.05;

azimuth_grid =(-2*res:res:2*res)*pi/180;
elevation_grid =(-res:res:res)*pi/180;
e_theta_re = zeros(numel(elevation_grid),numel(azimuth_grid),2);
e_theta_re(2,2:end-1,1) = 1:numel(azimuth_grid)-2;
e_theta_re(:,:,2) = -e_theta_re(:,:,1);
zr = zeros(numel(elevation_grid),numel(azimuth_grid),2);
element_pos = rand(3,2);
flags = [];


x = 90;
y = 10;
z = 113;

x = round(x/res)*res;
y = round(y/res)*res;
z = round(z/res)*res;

R = quadriga_lib.calc_rotation_matrix([x;y;z]*pi/180);

a = struct('e_theta', complex(e_theta_re, zr), 'e_phi', complex(zr, zr), ...
    'azimuth_grid', azimuth_grid, 'elevation_grid', elevation_grid, 'element_pos', element_pos);
r = quadriga_lib.rotate_pattern(a, [x; y; z] * pi / 180, flags);
e_theta_re_r = real(r.e_theta); e_theta_im_r = imag(r.e_theta); e_phi_re_r = real(r.e_phi); e_phi_im_r = imag(r.e_phi);
azimuth_grid_r = r.azimuth_grid; elevation_grid_r = r.elevation_grid; element_pos_r = r.element_pos;

assertElementsAlmostEqual( diff( azimuth_grid_r*180/pi ) , ones(1,numel(azimuth_grid_r)-1)*0.05, 'absolute', 1e-12 );
assertElementsAlmostEqual( diff( elevation_grid_r*180/pi ) , ones(1,numel(elevation_grid_r)-1)*0.05, 'absolute', 1e-12 );
assertElementsAlmostEqual( element_pos_r , reshape(R,3,3) * element_pos, 'absolute', 1e-12 );

[~,ii] = min(abs(azimuth_grid_r*180/pi - z));
[~,jj] = min(abs(elevation_grid_r*180/pi + y));

assertElementsAlmostEqual( azimuth_grid_r(ii)*180/pi , z, 'absolute', 1e-12 );
assertElementsAlmostEqual( elevation_grid_r(jj)*180/pi , -y, 'absolute', 1e-12 );

assertTrue( all(abs( e_theta_re_r(:,1) ) < 1e-12) );
assertTrue( all(abs( e_theta_re_r(:,end) ) < 1e-12) );
assertTrue( all(abs( e_theta_re_r(1,:) ) < 1e-12) );
assertTrue( all(abs( e_theta_re_r(end,:) ) < 1e-12) );

assertTrue( all(abs( e_theta_re_r(:,jj) ) < 1e-12) );

assertTrue( all(abs( e_phi_re_r(:,1) ) < 1e-12) );
assertTrue( all(abs( e_phi_re_r(:,end) ) < 1e-12) );
assertTrue( all(abs( e_phi_re_r(1,:) ) < 1e-12) );
assertTrue( all(abs( e_phi_re_r(end,:) ) < 1e-12) );

assertTrue( all(abs( e_theta_im_r(:) ) < 1e-12) );
assertTrue( all(abs( e_phi_im_r(:) ) < 1e-12) );

q = quadriga_lib.rotate_pattern(r, [0; 0; -z] * pi / 180, flags);
q = quadriga_lib.rotate_pattern(q, [0; -y; 0] * pi / 180, flags);
q = quadriga_lib.rotate_pattern(q, [-x; 0; 0] * pi / 180, flags);

assertElementsAlmostEqual( element_pos, q.element_pos, 'absolute', 1e-12 );

% Single element rotation
try
    out = quadriga_lib.rotate_pattern(ant, [0; 0; pi/2], 'pattern', 3);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Input ''i_element'' contains an index that is out of range.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

ant = quadriga_lib.copy_element(ant,1,[2,3]);
ant = quadriga_lib.copy_element(ant,[1,2],[2,3]);
out = quadriga_lib.rotate_pattern(ant, [0; 0; pi/2], 'nogrid', [2,3]);

tmp = real(out.e_theta(:,:,1));
[~,ii] = max(tmp(:));
[s0,s1] = ind2sub(size(tmp),ii);
assertEqual(s0,91);
assertEqual(s1,181);

tmp = real(out.e_theta(:,:,2));
[~,ii] = max(tmp(:));
[s0,s1] = ind2sub(size(tmp),ii);
assertEqual(s0,91);
assertEqual(s1,271);

tmp = real(out.e_theta(:,:,3));
[~,ii] = max(tmp(:));
[s0,s1] = ind2sub(size(tmp),ii);
assertEqual(s0,91);
assertEqual(s1,271);

%% Errors
try
    quadriga_lib.rotate_pattern( e_theta_re, [0; 0; 0] );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Input ''arrayant_in'' must be an arrayant struct or struct array.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

try
    [~, ~] = quadriga_lib.rotate_pattern( ant, [0; 0; 0] );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Wrong number of output arguments.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

%% Multi-frequency (struct-array) tests

% Build a 2-entry frequency-dependent struct array
mf_ant = quadriga_lib.generate_antenna('custom', [], [], [5, 20]);
mf_ant.center_freq = 1e9;  % ensure field exists for struct-array assembly

clear mf_multi
mf_multi(1) = mf_ant;
mf_multi(2) = mf_ant;
mf_multi(1).center_freq = 3.5e9;
mf_multi(2).center_freq = 28e9;

%% Basic dispatch: struct array in -> struct array out
out_mf = quadriga_lib.rotate_pattern(mf_multi, [0; 0; pi/2]);
assertEqual(numel(out_mf), 2);

for k = 1:2
    [~,ii] = max(real(out_mf(k).e_theta(:)));
    [s0,s1] = ind2sub(size(real(out_mf(k).e_theta)), ii);
    assertEqual(s0, 91);
    assertEqual(s1, 271);
end

% Per-entry center_freq preserved
assertElementsAlmostEqual(out_mf(1).center_freq, 3.5e9, 'absolute', 1e-3);
assertElementsAlmostEqual(out_mf(2).center_freq, 28e9,  'absolute', 1e-3);

% Input struct array not mutated (copy=true in wrapper)
assertElementsAlmostEqual(real(mf_multi(1).e_theta), real(mf_ant.e_theta), 'absolute', 1e-14);
assertElementsAlmostEqual(real(mf_multi(2).e_theta), real(mf_ant.e_theta), 'absolute', 1e-14);

% Grid not adjusted in multi-freq mode (always no-grid-adj internally)
assertElementsAlmostEqual(out_mf(1).azimuth_grid,   mf_ant.azimuth_grid,   'absolute', 1e-14);
assertElementsAlmostEqual(out_mf(1).elevation_grid, mf_ant.elevation_grid, 'absolute', 1e-14);
assertElementsAlmostEqual(out_mf(2).azimuth_grid,   mf_ant.azimuth_grid,   'absolute', 1e-14);
assertElementsAlmostEqual(out_mf(2).elevation_grid, mf_ant.elevation_grid, 'absolute', 1e-14);

%% Equivalence with single-freq no-grid-adj modes
% multi {} equals single 'nogrid' (pattern and polarization, no grid adjustment)
% multi 'pattern' equals single {'pattern','nogrid'}
% multi 'pol' equals single 'pol'
ref_0 = quadriga_lib.rotate_pattern(mf_ant, [pi/6; pi/4; pi/3], 'nogrid');
ref_1 = quadriga_lib.rotate_pattern(mf_ant, [pi/6; pi/4; pi/3], {'pattern', 'nogrid'});
ref_2 = quadriga_lib.rotate_pattern(mf_ant, [pi/6; pi/4; pi/3], 'pol');

out_0 = quadriga_lib.rotate_pattern(mf_multi, [pi/6; pi/4; pi/3]);
out_1 = quadriga_lib.rotate_pattern(mf_multi, [pi/6; pi/4; pi/3], 'pattern');
out_2 = quadriga_lib.rotate_pattern(mf_multi, [pi/6; pi/4; pi/3], 'pol');

for k = 1:2
    assertElementsAlmostEqual(real(out_0(k).e_theta), real(ref_0.e_theta), 'absolute', 1e-12);
    assertElementsAlmostEqual(imag(out_0(k).e_theta), imag(ref_0.e_theta), 'absolute', 1e-12);
    assertElementsAlmostEqual(real(out_0(k).e_phi),   real(ref_0.e_phi),   'absolute', 1e-12);
    assertElementsAlmostEqual(imag(out_0(k).e_phi),   imag(ref_0.e_phi),   'absolute', 1e-12);

    assertElementsAlmostEqual(real(out_1(k).e_theta), real(ref_1.e_theta), 'absolute', 1e-12);
    assertElementsAlmostEqual(real(out_1(k).e_phi),   real(ref_1.e_phi),   'absolute', 1e-12);

    assertElementsAlmostEqual(real(out_2(k).e_theta), real(ref_2.e_theta), 'absolute', 1e-12);
    assertElementsAlmostEqual(real(out_2(k).e_phi),   real(ref_2.e_phi),   'absolute', 1e-12);
end

%% Flag sets: the redundant 'nogrid' in vector form, and {'pattern','pol'} equals the default
out_3 = quadriga_lib.rotate_pattern(mf_multi, [pi/6; pi/4; pi/3], 'nogrid');
out_4 = quadriga_lib.rotate_pattern(mf_multi, [pi/6; pi/4; pi/3], {'pattern', 'nogrid'});
assertEqual(out_3, out_0);
assertEqual(out_4, out_1);
assertEqual(quadriga_lib.rotate_pattern(mf_ant, [pi/6; pi/4; pi/3], {'pattern', 'pol', 'nogrid'}), ref_0);

% Single-element flag sets: default adjusts the grid, 'pol' keeps it and the element positions
o3 = [pi/6; pi/4; pi/3];
d_def = quadriga_lib.rotate_pattern(mf_ant, o3);
d_pp  = quadriga_lib.rotate_pattern(mf_ant, o3, {'pattern', 'pol'});
assertEqual(d_def, d_pp);
d_pol = quadriga_lib.rotate_pattern(mf_ant, o3, 'pol');
assertEqual(d_pol.azimuth_grid, mf_ant.azimuth_grid);
assertEqual(d_pol.element_pos, mf_ant.element_pos);

%% A call without output argument returns the result as ans (both branches)
quadriga_lib.rotate_pattern(mf_ant, [pi/6; pi/4; pi/3], 'nogrid');
assertEqual(ans, ref_0); %#ok<NOANS>
quadriga_lib.rotate_pattern(mf_multi, [pi/6; pi/4; pi/3]);
assertEqual(ans, out_0); %#ok<NOANS>

%% Element selection in multi-freq mode
mf_ant3 = quadriga_lib.copy_element(mf_ant, 1, [2,3]);  % 3-element antenna
clear mf_multi3
mf_multi3(1) = mf_ant3;
mf_multi3(2) = mf_ant3;
mf_multi3(1).center_freq = 3.5e9;
mf_multi3(2).center_freq = 28e9;

% Rotate only elements 2 and 3 (element 1 stays put)
out_mf = quadriga_lib.rotate_pattern(mf_multi3, [0; 0; pi/2], [], [2,3]);

for k = 1:2
    % Element 1 unrotated
    tmp = real(out_mf(k).e_theta(:,:,1));
    [~,ii] = max(tmp(:));
    [s0,s1] = ind2sub(size(tmp), ii);
    assertEqual(s0, 91);
    assertEqual(s1, 181);

    % Elements 2, 3 rotated
    for e = 2:3
        tmp = real(out_mf(k).e_theta(:,:,e));
        [~,ii] = max(tmp(:));
        [s0,s1] = ind2sub(size(tmp), ii);
        assertEqual(s0, 91);
        assertEqual(s1, 271);
    end
end

%% Error: orientation with other than 3 elements
try
    out = quadriga_lib.rotate_pattern(mf_multi, [0; 0]);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Input ''orientation'' must have 3 elements.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

%% Error: unknown or repeated flag, also for a struct array
for flg = { 'bogus', {'pattern', 'pattern'} }
    for ci = {mf_ant, mf_multi}
        try
            out = quadriga_lib.rotate_pattern(ci{1}, [0; 0; 1], flg{1});
            error('moxunit:exceptionNotRaised', 'Expected an error!');
        catch ME
            if strcmp(ME.identifier, 'moxunit:exceptionNotRaised')
                error('moxunit:exceptionNotRaised', 'Expected an error!');
            end
        end
    end
end

%% Error: a subset needs all elements when the grid is adjusted
try
    irr = mf_ant3;   % irregular azimuth grid: the rotation resamples the grid
    ia = [1:100, 150:361];
    irr.azimuth_grid = irr.azimuth_grid(ia);
    irr.e_theta = irr.e_theta(:, ia, :);
    irr.e_phi = irr.e_phi(:, ia, :);
    out = quadriga_lib.rotate_pattern(irr, [0; 0; 1], [], [2,3]);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Input ''i_element'' must select all elements when the sampling grid is adjusted; set the flag ''nogrid'' to keep the grid.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

%% A single struct that is not valid: the error names the input
try
    bad = mf_ant;
    bad.e_phi = zeros(2, 2);
    out = quadriga_lib.rotate_pattern(bad, [0; 0; 1]);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Input ''arrayant_in'' is not valid: Sizes of ''e_theta'' and ''e_phi'' do not match.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

%% A column struct array gives a column struct array
assertEqual( size( quadriga_lib.rotate_pattern(mf_multi(:), [0; 0; pi/2]) ), [2, 1] );


end
