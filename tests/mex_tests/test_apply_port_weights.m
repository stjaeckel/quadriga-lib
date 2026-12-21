% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_apply_port_weights
% MEX interface test for quadriga_lib.apply_port_weights.
% Physics validation lives in the Catch2 suite (test_apply_port_weights.cpp).

%% Port centers
two = quadriga_lib.generate_antenna('3GPP', 30, 299792458, [], [1, 4], [], [], [1, 2]);
out = quadriga_lib.apply_port_weights( two, 'center' );
assertElementsAlmostEqual( out.element_pos(2,:), [-0.5, 0.5], 'absolute', 1e-6 );
out = quadriga_lib.apply_port_weights( two );
assertElementsAlmostEqual( out.element_pos(2,:), [0, 0], 'absolute', 1e-12 );

% Port weights that change with frequency: one position for all entries, from the weight power averaged over them
a = quadriga_lib.generate_antenna('3GPP', 10, 3e9, [], [2,1,1,1], [0.5,0.5,1,1], 1);
m = a; m(2) = a;
m(1).port_weights = [1; 0.1]; m(2).port_weights = [0.5; 1]; m(2).center_freq = 3.1e9;
out = quadriga_lib.apply_port_weights( m, 'center' );
w = (abs(m(1).port_weights).^2 + abs(m(2).port_weights).^2) / 2;
expected = a.element_pos * w / sum(w);
assertEqual( numel(out), 2 );
assertElementsAlmostEqual( out(1).element_pos, expected, 'absolute', 1e-12 );
assertElementsAlmostEqual( out(2).element_pos, expected, 'absolute', 1e-12 );
d = quadriga_lib.calc_directivity( out );
assertEqual( numel(d), 2 );

%% freq_new
% One struct: a single freq_new is stored as center_freq (0 or NaN: no phase); negative and infinite values throw.
% Struct array: freq_new picks the entries to interpolate and must be positive and finite.
a = quadriga_lib.generate_antenna('xpol', 10, 3e9);
out = quadriga_lib.apply_port_weights( a, [], [], [], 0 );
assertEqual( out.center_freq, 0 );
out = quadriga_lib.apply_port_weights( a, [], [], [], NaN );
assertTrue( isnan(out.center_freq) );
m = a; m(2) = a; m(2).center_freq = 3.1e9;
cases = { {a, -1}, {a, Inf}, {m, 0}, {m, -1}, {m, NaN} };
m0 = m; m0(2).center_freq = 0; % With more than one entry, a stored 0 cannot be bracketed
try
    out = quadriga_lib.apply_port_weights( m0 );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, 'center_freq'))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "center_freq", GOT: "',ME.message,'"']);
    end
end
for k = 1:numel(cases)
    try
        out = quadriga_lib.apply_port_weights( cases{k}{1}, [], [], [], cases{k}{2} );
        error('moxunit:exceptionNotRaised', 'Expected an error!');
    catch ME
        expectedErrorMessage = 'freq_new';
        if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
            error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
        end
    end
end

%% Single-frequency

azimuth_grid    = [-1.5,0,1.5,2] * pi/2;
elevation_grid  = [-0.9,0,0.9] * pi/2;
e_theta_re      = ones(3,4,2);
e_theta_im      = ones(3,4,2)*2;
e_phi_re        = ones(3,4,2)*3;
e_phi_im        = ones(3,4,2)*4;
element_pos     = zeros(3,2);
port_weights_re     = [1;1];
port_weights_im     = [0;0];
center_freq     = 2e9;

ant_in = struct('e_theta', complex(e_theta_re, e_theta_im), 'e_phi', complex(e_phi_re, e_phi_im), ...
   'azimuth_grid', azimuth_grid, 'elevation_grid', elevation_grid, 'element_pos', element_pos, ...
   'port_weights', complex(port_weights_re, port_weights_im));

% Struct with center frequency and name
ant = quadriga_lib.apply_port_weights( mk_ant( e_theta_re, e_theta_im, e_phi_re, e_phi_im, ...
    azimuth_grid, elevation_grid, element_pos, port_weights_re, port_weights_im, center_freq, 'bla') );

assertElementsAlmostEqual( real(ant.e_theta), ones(3,4)*2, 'absolute', 1e-14 );
assertElementsAlmostEqual( imag(ant.e_theta), ones(3,4)*4, 'absolute', 1e-14 );
assertElementsAlmostEqual( real(ant.e_phi), ones(3,4)*6, 'absolute', 1e-14 );
assertElementsAlmostEqual( imag(ant.e_phi), ones(3,4)*8, 'absolute', 1e-14 );
assertEqual( ant.center_freq, center_freq );
assertEqual( ant.name, 'bla' );

% Combined inputs, combined output
ant = quadriga_lib.apply_port_weights( ant_in, [], [], [], 3e9 );
assertElementsAlmostEqual( real(ant.e_theta), ones(3,4)*2, 'absolute', 1e-14 );
assertElementsAlmostEqual( imag(ant.e_theta), ones(3,4)*4, 'absolute', 1e-14 );
assertElementsAlmostEqual( real(ant.e_phi), ones(3,4)*6, 'absolute', 1e-14 );
assertElementsAlmostEqual( imag(ant.e_phi), ones(3,4)*8, 'absolute', 1e-14 );
assertEqual( ant.center_freq, 3e9 );

e_theta_re      = ones(3,4);
e_theta_im      = zeros(3,4);
e_phi_re        = ones(3,4);
e_phi_im        = zeros(3,4);
element_pos     = ones(3,1);
port_weights_re     = 1;
port_weights_im     = 0;
center_freq     = 2e9;

out = quadriga_lib.apply_port_weights( mk_ant( e_theta_re, e_theta_im, e_phi_re, e_phi_im, ...
    azimuth_grid, elevation_grid, element_pos, port_weights_re, port_weights_im, center_freq) );

assertTrue( real(out.e_theta(1,1)) ~= 0 );
assertTrue( imag(out.e_theta(1,1)) ~= 0 );
assertTrue( real(out.e_phi(1,1)) ~= 0 );
assertTrue( imag(out.e_phi(1,1)) ~= 0 );

out = quadriga_lib.apply_port_weights( mk_ant( e_theta_re, e_theta_im, e_phi_re, e_phi_im, ...
    azimuth_grid, elevation_grid, [0;0;0], 1, 0) );

assertElementsAlmostEqual( real(out.e_theta), e_theta_re, 'absolute', 1e-14 );
assertElementsAlmostEqual( imag(out.e_theta), e_theta_im, 'absolute', 1e-14 );
assertElementsAlmostEqual( real(out.e_phi), e_phi_re, 'absolute', 1e-14 );
assertElementsAlmostEqual( imag(out.e_phi), e_phi_im, 'absolute', 1e-14 );

% Grid interpolation
ant = quadriga_lib.generate_antenna('3gpp', 10, [], [], 2, 0.0);
ant.e_theta(:,:,2) = 2 * ant.e_theta(:,:,2);
ant.port_weights = complex([1;1], [0;0]);

out = quadriga_lib.apply_port_weights(ant);
quadriga_lib.apply_port_weights(ant); % Without output argument, the struct goes to ans
assertTrue( exist('ans', 'var') == 1 && isequal(ans, out) );
assertElementsAlmostEqual( real(out.e_theta), 3*real(ant.e_theta(:,:,1)), 'absolute', 1e-14 );

az_grid = linspace(-pi, pi, 73);
out = quadriga_lib.apply_port_weights(ant, [], az_grid, [], 3.0e9);
assertElementsAlmostEqual( real(out.e_theta(:,1:2:end)), 3*real(ant.e_theta(:,:,1)), 'absolute', 1e-14 );

el_grid = linspace(-pi/2, pi/2, 37);
out = quadriga_lib.apply_port_weights(ant, [], [], el_grid, 3.0e9);
assertElementsAlmostEqual( real(out.e_theta(1:2:end,:)), 3*real(ant.e_theta(:,:,1)), 'absolute', 1e-14 );

directivity_ant = quadriga_lib.calc_directivity(ant,1);
directivity_out = quadriga_lib.calc_directivity(out);
assertElementsAlmostEqual( directivity_ant, directivity_out, 'absolute', 0.1 );

ant.element_pos(2,:) = [-0.25, 0.25];
out = quadriga_lib.apply_port_weights(ant);
directivity_out = quadriga_lib.calc_directivity(out);
assertTrue(directivity_out > directivity_ant + 1.2);

%% Errors
try
    out = quadriga_lib.apply_port_weights( ant, [],[],[],[],[],[]);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Wrong number of input arguments.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

try
    [~,~] = quadriga_lib.apply_port_weights( ant );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Wrong number of output arguments.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

try
    ant_bad = mk_ant( e_theta_re, e_theta_im, e_phi_re, e_phi_im, ...
        azimuth_grid, elevation_grid, element_pos, port_weights_re, port_weights_im);
    ant_bad.e_theta = ant_bad.e_theta(:,2:end);
    out = quadriga_lib.apply_port_weights( ant_bad );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Sizes of ''e_theta'' and ''e_phi'' do not match.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

try
    out = quadriga_lib.apply_port_weights( mk_ant( e_theta_re, e_theta_im, e_phi_re, e_phi_im, ...
        azimuth_grid(1:2), elevation_grid, element_pos, port_weights_re, port_weights_im) );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Number of elements in ''azimuth_grid'' does not match number of columns in pattern data.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

try
    out = quadriga_lib.apply_port_weights( mk_ant( e_theta_re, e_theta_im, e_phi_re, e_phi_im, ...
        azimuth_grid, elevation_grid, 1, port_weights_re, port_weights_im) );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Size of ''element_pos'' must be either empty or match [3, n_elements]';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

try
    out = quadriga_lib.apply_port_weights( mk_ant( e_theta_re, e_theta_im, e_phi_re, e_phi_im, ...
        azimuth_grid, elevation_grid, element_pos, [1;1], [0;0]) );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = '''port_weights'' must have one row per element';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end


%% Multi-frequency

% Build a 3-entry multi-freq struct array (scale=1,2,3 at 1/2/3 GHz)
freqs_mf = [1e9, 2e9, 3e9];
clear ant_mf;
for i = 1:length(freqs_mf)
    ant_mf(i).e_theta      = complex(ones(3,4) * i, zeros(3,4));
    ant_mf(i).e_phi        = complex(zeros(3,4), zeros(3,4));
    ant_mf(i).azimuth_grid    = azimuth_grid;
    ant_mf(i).elevation_grid  = elevation_grid;
    ant_mf(i).element_pos     = zeros(3,1);
    ant_mf(i).port_weights     = complex(1, 0);
    ant_mf(i).center_freq     = freqs_mf(i);
end

% Multi-freq input → struct array output (default = 1:1 with input)
out = quadriga_lib.apply_port_weights(ant_mf);
assertEqual( length(out), 3 );
assertEqual( size( quadriga_lib.apply_port_weights(ant_mf(:)) ), [3, 1] );              % a column stays a column
assertEqual( size( quadriga_lib.apply_port_weights(ant_mf(:), [], [], [], [1e9, 2e9]) ), [1, 2] );  % other count: 1xN
for i = 1:3
    assertElementsAlmostEqual( real(out(i).e_theta), ones(3,4) * i, 'absolute', 1e-12 );
    assertEqual( out(i).center_freq, freqs_mf(i) );
end

% Multi-freq input + scalar freq → single struct output (exact match)
out = quadriga_lib.apply_port_weights(ant_mf, [], [], [], 2e9);
assertEqual( length(out), 1 );
assertTrue( isstruct(out) );
assertElementsAlmostEqual( real(out.e_theta), ones(3,4) * 2, 'absolute', 1e-12 );
assertEqual( out.center_freq, 2e9 );

% Multi-freq input + vector freq → struct array output (interpolated)
out = quadriga_lib.apply_port_weights(ant_mf, [], [], [], [1.5e9, 2.5e9]);
assertEqual( length(out), 2 );
% SLERP of in-phase reals collapses to linear blend → midpoints = 1.5 and 2.5
assertElementsAlmostEqual( real(out(1).e_theta), ones(3,4) * 1.5, 'absolute', 1e-10 );
assertElementsAlmostEqual( real(out(2).e_theta), ones(3,4) * 2.5, 'absolute', 1e-10 );
assertEqual( out(1).center_freq, 1.5e9 );
assertEqual( out(2).center_freq, 2.5e9 );

% Single struct input + vector freq → struct array output (all clamped to that entry)
out = quadriga_lib.apply_port_weights(ant_mf(2), [], [], [], [1e9, 2e9, 3e9]);
assertEqual( length(out), 3 );
for i = 1:3
    assertElementsAlmostEqual( real(out(i).e_theta), ones(3,4) * 2, 'absolute', 1e-12 );
end
assertEqual( out(1).center_freq, 1e9 );
assertEqual( out(2).center_freq, 2e9 );
assertEqual( out(3).center_freq, 3e9 );

% Clamping at boundaries
out = quadriga_lib.apply_port_weights(ant_mf, [], [], [], [0.5e9, 10e9]);
assertEqual( length(out), 2 );
assertElementsAlmostEqual( real(out(1).e_theta), ones(3,4) * 1, 'absolute', 1e-12 );
assertElementsAlmostEqual( real(out(2).e_theta), ones(3,4) * 3, 'absolute', 1e-12 );

% Default output preserves input order even when center_freqs are unsorted
clear ant_unsorted;
for i = 1:3
    ant_unsorted(i).e_theta      = complex(ones(3,4) * i, zeros(3,4));
    ant_unsorted(i).e_phi        = complex(zeros(3,4), zeros(3,4));
    ant_unsorted(i).azimuth_grid    = azimuth_grid;
    ant_unsorted(i).elevation_grid  = elevation_grid;
    ant_unsorted(i).element_pos     = zeros(3,1);
    ant_unsorted(i).port_weights     = complex(1, 0);
end
ant_unsorted(1).center_freq = 2e9;
ant_unsorted(2).center_freq = 1e9;
ant_unsorted(3).center_freq = 3e9;
out = quadriga_lib.apply_port_weights(ant_unsorted);
assertEqual( length(out), 3 );
assertEqual( out(1).center_freq, 2e9 );
assertEqual( out(2).center_freq, 1e9 );
assertEqual( out(3).center_freq, 3e9 );

% Unsorted freq_new is allowed; outputs match positionally
out = quadriga_lib.apply_port_weights(ant_mf, [], [], [], [3e9, 1e9, 2e9]);
assertEqual( length(out), 3 );
assertElementsAlmostEqual( real(out(1).e_theta), ones(3,4) * 3, 'absolute', 1e-12 );
assertElementsAlmostEqual( real(out(2).e_theta), ones(3,4) * 1, 'absolute', 1e-12 );
assertElementsAlmostEqual( real(out(3).e_theta), ones(3,4) * 2, 'absolute', 1e-12 );

% Custom azimuth/elevation grids with multi-freq input
az_new = linspace(-pi, pi, 9);
el_new = linspace(-pi/2, pi/2, 5);
out = quadriga_lib.apply_port_weights(ant_mf, [], az_new, el_new);
assertEqual( length(out), 3 );
for i = 1:3
    assertEqual( length(out(i).azimuth_grid), 9 );
    assertEqual( length(out(i).elevation_grid), 5 );
    assertEqual( size(real(out(i).e_theta), 1), 5 );
    assertEqual( size(real(out(i).e_theta), 2), 9 );
end

% Coupling SLERP across frequencies (constant pattern, varying coupling)
clear ant_cpl;
for i = 1:2
    ant_cpl(i).e_theta      = complex(ones(3,4), zeros(3,4));
    ant_cpl(i).e_phi        = complex(zeros(3,4), zeros(3,4));
    ant_cpl(i).azimuth_grid    = azimuth_grid;
    ant_cpl(i).elevation_grid  = elevation_grid;
    ant_cpl(i).element_pos     = zeros(3,1);
end
ant_cpl(1).port_weights = 1; ant_cpl(1).center_freq = 1e9;
ant_cpl(2).port_weights = 3; ant_cpl(2).center_freq = 2e9;
% Midpoint: coupling SLERP of in-phase reals = 2; pattern = 1 → result = 2
out = quadriga_lib.apply_port_weights(ant_cpl, [], [], [], 1.5e9);
assertElementsAlmostEqual( real(out.e_theta), ones(3,4) * 2, 'absolute', 1e-10 );

% Polarimetric V and H both propagated through multi-freq combine
clear ant_pol;
for i = 1:2
    ant_pol(i).e_theta      = complex(ones(3,4) * i, zeros(3,4));
    ant_pol(i).e_phi        = complex(ones(3,4) * (-i), zeros(3,4));
    ant_pol(i).azimuth_grid    = azimuth_grid;
    ant_pol(i).elevation_grid  = elevation_grid;
    ant_pol(i).element_pos     = zeros(3,1);
    ant_pol(i).port_weights     = complex(1, 0);
end
ant_pol(1).center_freq = 1e9;
ant_pol(2).center_freq = 2e9;
out = quadriga_lib.apply_port_weights(ant_pol);
assertEqual( length(out), 2 );
assertElementsAlmostEqual( real(out(1).e_theta), ones(3,4) * 1,    'absolute', 1e-12 );
assertElementsAlmostEqual( real(out(1).e_phi),   ones(3,4) * (-1), 'absolute', 1e-12 );
assertElementsAlmostEqual( real(out(2).e_theta), ones(3,4) * 2,    'absolute', 1e-12 );
assertElementsAlmostEqual( real(out(2).e_phi),   ones(3,4) * (-2), 'absolute', 1e-12 );

% Multi-element antenna with non-trivial coupling, multi-freq
% 2 elements summed by coupling [1;1] → 1 port → 1 element output
clear ant_2e;
for i = 1:2
    ant_2e(i).e_theta      = complex(ones(3,4,2) * i, zeros(3,4,2));   % 2 elements
    ant_2e(i).e_phi        = complex(zeros(3,4,2), zeros(3,4,2));
    ant_2e(i).azimuth_grid    = azimuth_grid;
    ant_2e(i).elevation_grid  = elevation_grid;
    ant_2e(i).element_pos     = zeros(3,2);
    ant_2e(i).port_weights     = complex([1;1], [0;0]);
end
ant_2e(1).center_freq = 1e9;
ant_2e(2).center_freq = 2e9;
out = quadriga_lib.apply_port_weights(ant_2e);
assertEqual( length(out), 2 );
% Each entry: elem0+elem1 = 2*scale → 2 for entry 1, 4 for entry 2
assertElementsAlmostEqual( real(out(1).e_theta), ones(3,4) * 2, 'absolute', 1e-12 );
assertElementsAlmostEqual( real(out(2).e_theta), ones(3,4) * 4, 'absolute', 1e-12 );
% Output coupling is identity, output has 1 port → coupling is [1x1]
assertEqual( size(real(out(1).port_weights), 1), 1 );
assertEqual( size(real(out(1).port_weights), 2), 1 );

% Element-position-induced gain at multi-freq → 2 elements with offset → directivity gain
clear ant_dir;
ant_3gpp = quadriga_lib.generate_antenna('3gpp', 10, [], [], 2, 0.0);
ant_3gpp.port_weights = complex([1;1], [0;0]);
ant_3gpp.element_pos(2,:) = [-0.25, 0.25];
for i = 1:2
    ant_dir(i) = ant_3gpp;
    ant_dir(i).center_freq = (i==1)*2e9 + (i==2)*3e9;
end
out = quadriga_lib.apply_port_weights(ant_dir);
assertEqual( length(out), 2 );
d0 = quadriga_lib.calc_directivity(ant_3gpp, 1);
d1 = quadriga_lib.calc_directivity(out(1));
d2 = quadriga_lib.calc_directivity(out(2));
assertTrue( d1 > d0 + 1.2 );
assertTrue( d2 > d0 + 1.2 );

%% Multi-frequency errors

% Only the struct output: a second output is an error, also for multi-frequency results
try
    [~,~] = quadriga_lib.apply_port_weights(ant_mf);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Wrong number of output arguments.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Split mode (the arrayant fields as separate inputs) is not supported
try
    out = quadriga_lib.apply_port_weights( [], [], [], [], [1e9, 2e9], ones(3,4), zeros(3,4), 1 );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Wrong number of input arguments.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end
try
    out = quadriga_lib.apply_port_weights( [], [], [], [], [1e9, 2e9] );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Input ''arrayant_in'' must be an arrayant struct or struct array.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Invalid multi-freq input (mismatched azimuth grids across entries) caught by validation
clear ant_bad;
for i = 1:2
    ant_bad(i).e_theta      = complex(ones(3,4), zeros(3,4));
    ant_bad(i).e_phi        = complex(zeros(3,4), zeros(3,4));
    ant_bad(i).elevation_grid  = elevation_grid;
    ant_bad(i).element_pos     = zeros(3,1);
    ant_bad(i).port_weights     = complex(1, 0);
    ant_bad(i).center_freq     = (i==1)*1e9 + (i==2)*2e9;
end
ant_bad(1).azimuth_grid = azimuth_grid;
ant_bad(2).azimuth_grid = [-pi/2, 0, pi/2];   % wrong length / content
try
    out = quadriga_lib.apply_port_weights(ant_bad);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised')
        error('moxunit:exceptionNotRaised', 'Expected the C++ multi-freq validator to throw.');
    end
end

%% Propagation speed

% Two omni elements 0.2 m apart on the y-axis at 1 kHz, summed into one port
omni = quadriga_lib.generate_antenna('omni', 10);
ant_ac = omni;
ant_ac.e_theta = complex(cat(3, real(omni.e_theta), real(omni.e_theta)), cat(3, imag(omni.e_theta), imag(omni.e_theta)));
ant_ac.e_phi = complex(cat(3, real(omni.e_phi), real(omni.e_phi)), cat(3, imag(omni.e_phi), imag(omni.e_phi)));
ant_ac.element_pos = [0, 0; -0.1, 0.1; 0, 0];
ant_ac.port_weights = complex([1; 1], [0; 0]);
ant_ac.center_freq = 1000;

ie = 10; ia0 = 19; ia90 = 28;  % el = 0; az = 0 and 90 deg on the 10 deg grid (1-based)
expected = 2 * abs(cos(pi * 1000 * 0.2 / 344));

% Default (omitted or []): speed of light
out = quadriga_lib.apply_port_weights( ant_ac );
assertElementsAlmostEqual( abs(complex(real(out.e_theta(ie,ia90)), imag(out.e_theta(ie,ia90)))), 2, 'absolute', 1e-6 );
out2 = quadriga_lib.apply_port_weights( ant_ac, [], [], [], [], [] );
assertEqual( real(out2.e_theta), real(out.e_theta) );
assertEqual( imag(out2.e_theta), imag(out.e_theta) );

% Struct mode, 6th input
out = quadriga_lib.apply_port_weights( ant_ac, [], [], [], [], 344 );
assertElementsAlmostEqual( abs(complex(real(out.e_theta(ie,ia0)), imag(out.e_theta(ie,ia0)))), 2, 'absolute', 1e-6 );
assertElementsAlmostEqual( abs(complex(real(out.e_theta(ie,ia90)), imag(out.e_theta(ie,ia90)))), expected, 'absolute', 1e-6 );
assertElementsAlmostEqual( expected, 0.506, 'absolute', 1e-3 );

% Multi-frequency branch (vector frequency)
out = quadriga_lib.apply_port_weights( ant_ac, [], [], [], [500, 1000], 344 );
assertEqual( numel(out), 2 );
assertElementsAlmostEqual( abs(complex(real(out(1).e_theta(ie,ia90)), imag(out(1).e_theta(ie,ia90)))), ...
    2 * abs(cos(pi * 500 * 0.2 / 344)), 'absolute', 1e-6 );
assertElementsAlmostEqual( abs(complex(real(out(2).e_theta(ie,ia90)), imag(out(2).e_theta(ie,ia90)))), ...
    expected, 'absolute', 1e-6 );

% Invalid speeds
for v = [0, -344, NaN, Inf]
    try
        out = quadriga_lib.apply_port_weights( ant_ac, [], [], [], [], v );
        error('moxunit:exceptionNotRaised', 'Expected an error!');
    catch ME
        expectedErrorMessage = 'propagation_speed';
        if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
            error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
        end
    end
end

end

% Arrayant struct from the fields; omitted trailing fields are left out of the struct
function ant = mk_ant(e_theta_re, e_theta_im, e_phi_re, e_phi_im, azimuth_grid, elevation_grid, varargin)
ant = struct('e_theta', complex(e_theta_re, e_theta_im), 'e_phi', complex(e_phi_re, e_phi_im), ...
    'azimuth_grid', azimuth_grid, 'elevation_grid', elevation_grid);
names = {'element_pos', 'port_weights_re', 'port_weights_im', 'center_freq', 'name'};
for k = 1:numel(varargin)
    if k == 3
        ant.port_weights = complex(varargin{2}, varargin{3});
    elseif k ~= 2
        ant.(strrep(names{k}, 'port_weights_re', 'port_weights')) = varargin{k};
    end
end
end
