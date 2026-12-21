% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_calc_beamwidth
% MEX interface test for quadriga_lib.calc_beamwidth.
% Physics validation lives in the Catch2 suite (test_calc_beamwidth.cpp).

%% Short dipole: known elevation 3dB beamwidth = 90° (cos^2(el) shape)
ant = quadriga_lib.generate_antenna('dipole');
bw = quadriga_lib.calc_beamwidth(ant);
assertEqual( size(bw), [1, 4] );
assertElementsAlmostEqual( bw(1), 360.0, 'absolute', 0.05 );  % omni in azimuth
assertElementsAlmostEqual( bw(2),  90.0, 'absolute', 0.02 );  % default: exactly half power, cos^2(45°) = 1/2
assertElementsAlmostEqual( bw(4),   0.0, 'absolute', 0.5  );  % broadside

% An explicit 3 dB is slightly less than half power: 2 acos(10^-0.15) = 89.86°
bw = quadriga_lib.calc_beamwidth(ant, [], 3);
assertElementsAlmostEqual( bw(2), 89.86, 'absolute', 0.02 );

%% Custom antenna recovers its input 3dB beamwidth
% Columns: azimuth beamwidth, elevation beamwidth, azimuth pointing, elevation pointing
ant_c = quadriga_lib.generate_antenna('custom', 1.0, NaN, [30, 20]);
bw = quadriga_lib.calc_beamwidth(ant_c);
assertEqual( size(bw), [1, 4] );
assertElementsAlmostEqual( bw(1), 30.0, 'absolute', 0.5 );
assertElementsAlmostEqual( bw(2), 20.0, 'absolute', 0.5 );
assertElementsAlmostEqual( bw(3),  0.0, 'absolute', 0.1 );
assertElementsAlmostEqual( bw(4),  0.0, 'absolute', 0.1 );

%% Threshold parameter: 6 dB clearly wider than 3 dB
bw3 = quadriga_lib.calc_beamwidth(ant_c, [], 3);
bw6 = quadriga_lib.calc_beamwidth(ant_c, [], 6);
assert( bw6(1) > bw3(1) + 5 );

% Empty threshold falls back to the default (half power, 10 log10(2) dB)
bw_half = quadriga_lib.calc_beamwidth(ant_c, [], 10*log10(2));
bw_empty = quadriga_lib.calc_beamwidth(ant_c, [], []);
assertElementsAlmostEqual( bw_half, bw_empty, 'absolute', 1e-9 );

%% Multi-element antenna: per-element pointing via rotation
% Build 2 elements pointing at +45° and -45° in azimuth
ant2 = ant_c;
ant2.e_theta = repmat(ant_c.e_theta, [1 1 2]);
ant2.e_phi   = repmat(ant_c.e_phi,   [1 1 2]);
ant2.element_pos = zeros(3, 2);
ant2.port_weights = eye(2);
ant2 = quadriga_lib.rotate_pattern(ant2, [0; 0; pi/4], 'nogrid', 1);
ant2 = quadriga_lib.rotate_pattern(ant2, [0; 0; -pi/4], 'nogrid', 2);

bw = quadriga_lib.calc_beamwidth(ant2);
assertEqual( size(bw), [2, 4] );
assertElementsAlmostEqual( bw(:,3), [45; -45], 'absolute', 0.5 );

% Subset selection picks only the requested element
bw = quadriga_lib.calc_beamwidth(ant2, 2);
assertEqual( size(bw), [1, 4] );
assertElementsAlmostEqual( bw(3), -45, 'absolute', 0.5 );

%% xpol: 2 cross-polarized isotropic elements -> full grid for both
ant_xp = quadriga_lib.generate_antenna('xpol');
bw = quadriga_lib.calc_beamwidth(ant_xp);
assertEqual( size(bw), [2, 4] );
assertElementsAlmostEqual( bw(:,1), [360; 360], 'absolute', 0.05 );
assertElementsAlmostEqual( bw(:,2), [180; 180], 'absolute', 0.05 );

% Empty i_element -> all elements
bw = quadriga_lib.calc_beamwidth(ant_xp, []);
assertElementsAlmostEqual( bw(:,1), [360; 360], 'absolute', 0.05 );

%% Multi-frequency struct array (n_freq = 2): [n_out, n_freq, 4]
ant_mf = [ant_c, ant_c];
bw = quadriga_lib.calc_beamwidth(ant_mf);
assertEqual( size(bw), [1, 2, 4] );
assertElementsAlmostEqual( bw(:,:,1), [30, 30], 'absolute', 0.5 );
assertElementsAlmostEqual( bw(:,:,2), [20, 20], 'absolute', 0.5 );
assertElementsAlmostEqual( bw(:,:,3), [0, 0], 'absolute', 0.1 );
assertElementsAlmostEqual( bw(:,:,4), [0, 0], 'absolute', 0.1 );

% Multi-frequency with i_element selection
bw = quadriga_lib.calc_beamwidth(ant_mf, [1, 1]);
assertEqual( size(bw), [2, 2, 4] );
assertElementsAlmostEqual( bw(:,:,1), [30, 30; 30, 30], 'absolute', 0.5 );

% The threshold also applies to a struct array: 6 dB is wider than half power
bw6 = quadriga_lib.calc_beamwidth(ant_mf, [], 6);
assert( all(bw6(1,:,1) > 35) );

% A struct array with one entry gives [n_out, 4]
assertEqual( size(quadriga_lib.calc_beamwidth(ant_c)), [1, 4] );

%% Without output argument, the result goes to ans
quadriga_lib.calc_beamwidth( ant_c );
assertTrue( exist('ans', 'var') == 1 );
assertElementsAlmostEqual( ans(1), 30.0, 'absolute', 0.5 );

%% Errors

% Split mode (the arrayant fields as separate inputs) is not supported
A = real(ant_c.e_theta); B = imag(ant_c.e_theta); C = real(ant_c.e_phi);
D = imag(ant_c.e_phi); E = ant_c.azimuth_grid; F = ant_c.elevation_grid;
try
    quadriga_lib.calc_beamwidth( A, B, C, D, E, F );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Wrong number of input arguments.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Non-struct input
try
    quadriga_lib.calc_beamwidth( A, B );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Input ''arrayant'' must be an arrayant struct or struct array.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Element index out of bound
try
    [~] = quadriga_lib.calc_beamwidth( ant_c, 2 );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Input ''i_element'' contains an index that is out of range.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Too many output arguments (only one output)
try
    [~,~] = quadriga_lib.calc_beamwidth( ant_c );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Wrong number of output arguments.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% i_element = 0 (1-based violation)
try
    [~] = quadriga_lib.calc_beamwidth( ant_c, 0 );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = '''i_element'' cannot be 0';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Threshold not positive and finite
for t = [NaN, Inf, 0, -3]
    try
        [~] = quadriga_lib.calc_beamwidth( ant_c, [], t );
        error('moxunit:exceptionNotRaised', 'Expected an error!');
    catch ME
        expectedErrorMessage = 'Input ''threshold_dB'' must be positive and finite.';
        if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
            error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
        end
    end
end

end
