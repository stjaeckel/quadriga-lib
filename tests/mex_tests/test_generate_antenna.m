% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_generate_antenna
% MEX interface test for quadriga_lib.generate_antenna.
% Scope: each input position once on one type, omitted and [] inputs, outputs, other classes, error paths.
% Physics validation lives in the Catch2 suite (test_generate_antenna.cpp).

%% Basic call and output fields
ant = quadriga_lib.generate_antenna( 'omni', 30 );
assertEqual( size(ant.e_theta), [7, 13] );
assertEqual( real(ant.e_theta), ones(7, 13) );
assertEqual( real(ant.e_phi), zeros(7, 13) );
assertElementsAlmostEqual( ant.azimuth_grid, linspace(-pi, pi, 13), 'absolute', 1e-14 );       % [1, n_azimuth]
assertElementsAlmostEqual( ant.elevation_grid, linspace(-pi/2, pi/2, 7), 'absolute', 1e-14 );  % [1, n_elevation]
assertEqual( ant.element_pos, [0; 0; 0] );
assertEqual( ant.port_weights, 1 );
assertEqual( ant.center_freq, 299792458 );
assertTrue( strcmp(ant.name, 'iso') );                 % 'omni' is an alias of 'iso'
assertEqual( quadriga_lib.generate_antenna( 'iso', 30 ), ant );

%% Outputs: none sets ans
quadriga_lib.generate_antenna( 'omni', 30 );
assertEqual( ans, ant );

%% MATLAB string objects (Octave has no string class: double-quoted literals are char arrays there)
if ~exist( 'OCTAVE_VERSION', 'builtin' )
    assertEqual( quadriga_lib.generate_antenna( "omni", 30 ), ant );
    assert_throws( @() quadriga_lib.generate_antenna( [ "omni", "iso" ] ), 'Input ''type'' must be a string (character array).' );
end

%% Omitted and [] inputs give the defaults, at every position
ref = quadriga_lib.generate_antenna( 'omni' );
assertEqual( size(ref.e_theta), [19, 37] );                                       % res default 10 for omni
for k = 1 : 13
    args = cell(1, k);
    assertEqual( quadriga_lib.generate_antenna( 'omni', args{:} ), ref );
end

%% Each input reaches its C++ argument (positions 2 to 15)
a = quadriga_lib.generate_antenna( 'xpol', 30, 3e9 );                                % res, center_freq
assertEqual( size(a.e_theta), [7, 13, 2] );
assertEqual( a.center_freq, 3e9 );
a = quadriga_lib.generate_antenna( 'omni', 30, NaN );                                % NaN: default
assertEqual( a.center_freq, 299792458 );

a = quadriga_lib.generate_antenna('3gpp', 30, [], [], [2, 3]);                         % panel [M, N]
assertEqual( size(a.e_theta, 3), 6 );
assertElementsAlmostEqual( a.element_pos(:, 1:2), [0, 0; -0.5, -0.5; -0.25, 0.25], 'absolute', 1e-12 );

a = quadriga_lib.generate_antenna('ula', 30, [], [], [1, 2], 0.7);                     % spacing
assertElementsAlmostEqual( a.element_pos, [0, 0; -0.35, 0.35; 0, 0], 'absolute', 1e-12 );

a = quadriga_lib.generate_antenna('3gpp', 30, [], [], 4, [], [], 1);                       % ports
assertEqual( size(a.port_weights), [4, 1] );

a = quadriga_lib.generate_antenna('3gpp', 30, [], [], [], [], [2, 2]);             % pol [polarization, model]
assertEqual( size(a.e_theta, 3), 2 );
assertElementsAlmostEqual( real(a.e_theta(:, :, 2)), zeros(7, 13), 'absolute', 1e-12 );   % Model-2, zeta = 90 deg

a = quadriga_lib.generate_antenna('3gpp', 30, [], [], 2, [], [], 1, [30, 0]);          % steer: eq. 7.3-1, d_V = 0.5
assertElementsAlmostEqual( a.port_weights, [0.5 - 0.5i; 0.5 + 0.5i], 'absolute', 1e-12 );
a = quadriga_lib.generate_antenna('3gpp', 30, [], [], [1, 2], [], [], [1, 1], [0, 30]);  % pan: d_H = 0.5
assertElementsAlmostEqual( a.port_weights, [0.5 + 0.5i; 0.5 - 0.5i], 'absolute', 1e-12 );
steer = cat(3, [30, 0, 0; -30, 0, -20], [NaN, 0, 0; -30, 0, -20]);                     % two beams, one slice per panel
a = quadriga_lib.generate_antenna('3gpp', 30, [], [], [2, 1, 2], [], [], 1, steer(:, :, 1)); % one slice: all panels
assertEqual( size(a.port_weights), [4, 4] );
assertElementsAlmostEqual( a.port_weights(1:2, 2), [0.05 + 0.05i; 0.05 - 0.05i], 'absolute', 1e-12 );
a = quadriga_lib.generate_antenna('3gpp', 30, [], [], [2, 1, 2], [], [], 1, steer);
assertEqual( a.port_weights(:, 3), zeros(4, 1) );
assertElementsAlmostEqual( a.port_weights(3:4, 4), [0.05 + 0.05i; 0.05 - 0.05i], 'absolute', 1e-12 );

a = quadriga_lib.generate_antenna('custom', 30, [], [60, 90, 10]); % element, floor 10 dB
b = quadriga_lib.generate_antenna('custom', 30, [], 60);
p = real(a.e_theta).^2;
assertElementsAlmostEqual( min(p(:)) / max(p(:)), 0.1, 'absolute', 1e-12 );
assertTrue( max(abs(real(a.e_theta(:)) - real(b.e_theta(:)))) > 0.01 );

pat = quadriga_lib.generate_antenna('custom', 30, [], [60, 40]);
a = quadriga_lib.generate_antenna('3gpp', [], [], [], 2, [], [], [], [], [], [], [], pat); % pattern
assertEqual( size(a.e_theta), [7, 13, 2] );
assertElementsAlmostEqual( real(a.e_theta(:, :, 2)), real(pat.e_theta), 'absolute', 1e-12 );

a = quadriga_lib.generate_antenna('3gpp', 30, [], [], 2, [], [], 1, [], [], [], [], [], 'combine'); % flags
assertEqual( size(a.e_theta), [7, 13] );
assertElementsAlmostEqual( a.element_pos, [0; 0; 0], 'absolute', 1e-12 );

%% Other classes and orientation (one call)
a = quadriga_lib.generate_antenna('3gpp', 30, 3e9, [], [2; 3], 0.7, [3, 1], [1, 1], [10, 5]);
b = quadriga_lib.generate_antenna('3gpp', single(30), single(3e9), [], int32([2, 3]), single(0.7), [3; 1], uint8([1; 1]), single([10, 5]));
assertElementsAlmostEqual( real(b.e_theta), real(a.e_theta), 'absolute', 1e-12 );
assertElementsAlmostEqual( imag(b.port_weights), imag(a.port_weights), 'absolute', 1e-6 );         % steer rounded to single
assertElementsAlmostEqual( b.element_pos, a.element_pos, 'absolute', 1e-6 );         % spacing rounded to single
a = quadriga_lib.generate_antenna('3gpp', 30, [], [], 2, [], [], 1, [], [], [], [], [], {'combine'}); % flags as a cell array
assertEqual( size(a.e_theta, 3), 1 );

%% Errors
assert_throws( @() quadriga_lib.generate_antenna(), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.generate_antenna( 'omni', [], [], [], [], [], [], [], [], [], [], [], [], [], [] ), ...
    'Wrong number of input arguments.' );
assert_throws( @() out2( 'omni' ), 'Wrong number of output arguments.' );
assert_throws( @() quadriga_lib.generate_antenna( 'omni', [10, 20] ), 'Input ''res'' must be a scalar.' );
assert_throws( @() quadriga_lib.generate_antenna('3gpp', 30, [], [], -1), ...
    'Entries in ''panel'' must be non-negative integers.' );
assert_throws( @() quadriga_lib.generate_antenna('3gpp', 30, [], [], [], [], [], 1.5), ...
    'Entries in ''ports'' must be non-negative integers.' );
assert_throws( @() quadriga_lib.generate_antenna('3gpp', 30, [], [], [], [], NaN), ...
    'Entries in ''pol'' must be non-negative integers.' );
assert_throws( @() quadriga_lib.generate_antenna('3gpp', 30, [], [], [], [], [], [], [], [], [], [], 0.1), ...
    'Input ''pattern'' must be a 1x1 struct.' );
assert_throws( @() quadriga_lib.generate_antenna('omni', 30, [], 90), ...
    'Input ''element'' is not used by type ''omni''.' );                                             % C++
assert_throws( @() quadriga_lib.generate_antenna( 'bla' ), 'Input ''type'' has an unsupported value ''bla''.' ); % C++
assert_throws( @() quadriga_lib.generate_antenna('3GPP-UT', 30, [], [], [], [], [], [], [], [], 1.5), ...
    'Entries in ''locations'' must be non-negative integers.' );
assert_throws( @() quadriga_lib.generate_antenna('3GPP-UT', 30, [], [], [], [], [], [], [], [], 9), ...
    'Input ''locations'' must have labels from 1 to 8.' );                                          % C++

%% Complex fields: field patterns and port weights are complex arrays, the split fields are gone
a = quadriga_lib.generate_antenna('3gpp', 30, [], [], 2, [], [], 1, [30, 0]);
assertFalse( any(isfield(a, {'e_theta_re', 'e_theta_im', 'e_phi_re', 'e_phi_im', 'port_weights_re', 'port_weights_im'})) );
assertElementsAlmostEqual( a.port_weights, [0.5 - 0.5i; 0.5 + 0.5i], 'absolute', 1e-12 );
assertEqual( size(a.e_theta), [7, 13, 2] );
ref = quadriga_lib.calc_directivity(a);                                                      % Real and single input
b = a; b.e_theta = real(a.e_theta); b.e_phi = real(a.e_phi);
assertElementsAlmostEqual( quadriga_lib.calc_directivity(b), ref, 'absolute', 1e-12 );
b = a; b.e_theta = single(a.e_theta); b.e_phi = single(a.e_phi);
assertElementsAlmostEqual( quadriga_lib.calc_directivity(b), ref, 'absolute', 1e-5 );

%% device_size and locations (positions 10 and 11), labels stay 1-based
a = quadriga_lib.generate_antenna( '3GPP-UT', 30, [], [], [], [], [], [], [], [0.2, 0.1], [5, 1] );
assertEqual( size(a.e_theta, 3), 2 );
assertElementsAlmostEqual( a.element_pos, [0.1, -0.1; 0.05, -0.05; 0, 0], 'absolute', 1e-12 );
a = quadriga_lib.generate_antenna( '3GPP-CPE', 30, [], [], [], [], [], [], [], [], 7 );
assertElementsAlmostEqual( a.element_pos, [0; 0.1; 0.1], 'absolute', 1e-12 );

%% grip (position 12): TR 38.901 Table 7.6.14.2-2, one hand, 1 to 8.4 GHz; [] is 0
ref = quadriga_lib.generate_antenna( '3GPP-UT', 30, 7e9, [], [], [], [], [], [], [], [1, 7, 3, 5] );
a = quadriga_lib.generate_antenna( '3GPP-UT', 30, 7e9, [], [], [], [], [], [], [], [1, 7, 3, 5], 1 );
s = reshape( 10.^( -[0.7, 0.7, 3.3, 10.8] / 20 ), 1, 1, 4 );
assertElementsAlmostEqual( a.e_theta, ref.e_theta .* s, 'absolute', 1e-12 );
assertElementsAlmostEqual( a.e_phi, ref.e_phi .* s, 'absolute', 1e-12 );
assertElementsAlmostEqual( a.element_pos, ref.element_pos, 'absolute', 1e-12 );
for g = { [], 0 }                                                                       % [] and 0: no grip
    b = quadriga_lib.generate_antenna( '3GPP-UT', 30, 7e9, [], [], [], [], [], [], [], [1, 7, 3, 5], g{1} );
    assertElementsAlmostEqual( b.e_theta, ref.e_theta, 'absolute', 1e-12 );
end
b = quadriga_lib.generate_antenna( '3GPP-UT', 30, 7e9, [], [], [], [], [], [], [], [1, 7, 3, 5], uint8(1) );
assertElementsAlmostEqual( b.e_theta, a.e_theta, 'absolute', 1e-12 );
assert_throws( @() quadriga_lib.generate_antenna( '3GPP-UT', 30, 7e9, [], [], [], [], [], [], [], [], -1 ), ...
    'Input ''grip'' must be a non-negative integer.' );
assert_throws( @() quadriga_lib.generate_antenna( '3GPP-UT', 30, 7e9, [], [], [], [], [], [], [], [], 1.5 ), ...
    'Input ''grip'' must be a non-negative integer.' );
assert_throws( @() quadriga_lib.generate_antenna( '3GPP-UT', 30, 7e9, [], [], [], [], [], [], [], [], [1, 2] ), ...
    'Input ''grip'' must be a scalar.' );
assert_throws( @() quadriga_lib.generate_antenna( '3GPP', 30, 7e9, [], [], [], [], [], [], [], [], 1 ), ...
    'Input ''grip'' is not used by type ''3GPP''.' );                                                   % C++
assert_throws( @() quadriga_lib.generate_antenna( '3GPP-UT', 30, [], [], [], [], [], [], [], [], [], 1 ), ...
    '''center_freq'' is 299792450 Hz' );                                                                % C++, default frequency

end

% Request 2 outputs so that the output-count guard fires
function out2(varargin)
[~, ~] = quadriga_lib.generate_antenna( varargin{:} ); %#ok<ASGLU>
end

% Assert that fn() raises an error whose message contains expected (substring).
function assert_throws(fn, expected)
try
    fn();
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expected)) %#ok<STREMP>
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expected, '", GOT: "', ME.message, '"']);
    end
end
end
