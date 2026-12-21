% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_interpolate_pattern
% MEX interface test for quadriga_lib.interpolate_pattern.
% Scope: argument and output handling, index conversion, single- and multi-frequency mode, kernels, error paths.
% Physics validation lives in the Catch2 suites (test_interpolate_pattern.cpp).

%% Setup: two elements with two azimuth samples (0 and pi) each
% Element 1: e-theta in opposite phase (linear), e-phi in phase; element 2: e-theta with a 90 degree phase step
ant = struct( 'e_theta', complex(cat(3, [-2, 2], [1, 0]), cat(3, [-1, 1], [0, 1])), ...
    'e_phi', complex(cat(3, [3, 1], [0, 0]), cat(3, [6, 2], [0, 0])), ...
    'azimuth_grid', [0, pi], 'elevation_grid', 0 );
az = [0, 1, 2] * pi/4;
el = [-0.5, 0, 0.5];
c = cos([0, 1, 2] * pi/8);
s = sin([0, 1, 2] * pi/8);

%% Basic call and values
[ V, H, dist, az_loc, el_loc, gamma ] = quadriga_lib.interpolate_pattern( ant, az, el );
assertEqual( size(V), [2, 3] );
assertEqual( size(H), [2, 3] );
assertTrue( isa(V, 'double') && isa(gamma, 'double') );
assertElementsAlmostEqual( V, [ -2, -1, 0; c ] + 1j * [ -1, -0.5, 0; s ], 'absolute', 1e-5 );
assertElementsAlmostEqual( H, [ 3, 2.5, 2; 0, 0, 0 ] + 1j * [ 6, 5, 4; 0, 0, 0 ], 'absolute', 1e-5 );
assertElementsAlmostEqual( dist, zeros(2, 3), 'absolute', 1e-14 );
assertElementsAlmostEqual( az_loc, [ az; az ], 'absolute', 1e-5 );
assertElementsAlmostEqual( el_loc, [ el; el ], 'absolute', 1e-14 );
assertElementsAlmostEqual( gamma, zeros(2, 3), 'absolute', 1e-14 );

%% Optional inputs: element (1-based, permuted, repeated), [] and omitted give all elements
[ V_e, H_e ] = quadriga_lib.interpolate_pattern( ant, az, el, [2, 1, 2] );
assertEqual( V_e, V([2, 1, 2], :) );
assertEqual( H_e, H([2, 1, 2], :) );
assertEqual( quadriga_lib.interpolate_pattern( ant, az, el, [] ), V );
assertEqual( quadriga_lib.interpolate_pattern( ant, az, el, [2; 1; 2] ), V_e );        % Column vector
assertEqual( quadriga_lib.interpolate_pattern( ant, az, el, uint32([2, 1, 2]) ), V_e ); % Integer class

%% Unknown fields are ignored with strict = false, the known ones are still read; not in the output
ant_x = ant; ant_x.element_pos = [ 0.1, -0.2; 0, 0; 0, 0 ];
[ ~, ~, dist_x ] = quadriga_lib.interpolate_pattern( ant_x, az, el );
assertTrue( max( abs( dist_x(:) ) ) > 0.05 );
ant_x.note = 'x'; ant_x.strict = false;
[ ~, ~, dist_n ] = quadriga_lib.interpolate_pattern( ant_x, az, el );
assertElementsAlmostEqual( dist_n, dist_x, 'absolute', 1e-14 );
ant_o = quadriga_lib.copy_element( ant_x, 1, 2 );
assertFalse( isfield( ant_o, 'note' ) || isfield( ant_o, 'strict' ) );

%% Optional inputs: orientation (heading -pi/8 adds pi/8 to the local azimuth)
[ V_o, ~, ~, az_o ] = quadriga_lib.interpolate_pattern( ant, az, el, [], [0; 0; -pi/8] );
assertElementsAlmostEqual( az_o, [ az; az ] + pi/8, 'absolute', 1e-5 );
assertElementsAlmostEqual( real(V_o(2, :)), cos([0, 1, 2] * pi/8 + pi/16), 'absolute', 1e-5 );
assertEqual( quadriga_lib.interpolate_pattern( ant, az, el, [], [] ), V );
ori = zeros(3, 2, 3);
ori(3, 2, :) = -pi/8;                                                                    % Per output and angle
[ ~, ~, ~, az_o2 ] = quadriga_lib.interpolate_pattern( ant, az, el, [], ori );
assertElementsAlmostEqual( az_o2, [ az; az + pi/8 ], 'absolute', 1e-5 );

%% Optional inputs: element_pos (distance from the wavefront plane, minus the projection onto the direction)
pos = [ 1, 0; 0, 2; 0, 0 ];
[ ~, ~, dist_p ] = quadriga_lib.interpolate_pattern( ant, [0, pi/2], [0, 0], [], [], pos );
assertElementsAlmostEqual( dist_p, [ -1, 0; 0, -2 ], 'absolute', 1e-6 );
ant_p = ant;
ant_p.element_pos = pos;
[ ~, ~, dist_a ] = quadriga_lib.interpolate_pattern( ant_p, [0, pi/2], [0, 0] );  % Positions of the arrayant
assertEqual( dist_a, dist_p );
[ ~, ~, dist_e ] = quadriga_lib.interpolate_pattern( ant_p, [0, pi/2], [0, 0], [], [], [] );
assertEqual( dist_e, dist_p );

%% Optional inputs: use_kernel (auto = AVX2 where available)
assertEqual( quadriga_lib.interpolate_pattern( ant, az, el, [], [], [], [], [] ), V );
V_g = quadriga_lib.interpolate_pattern( ant, az, el, [], [], [], [], 1 );
assertElementsAlmostEqual( V_g, V, 'absolute', 1e-6 );                                % Single precision
assertEqual( quadriga_lib.interpolate_pattern( ant, az, el, [], [], [], [], true ), V_g ); % Logical 1 = GENERIC
has_avx2 = true;
try
    V_k = quadriga_lib.interpolate_pattern( ant, az, el, [], [], [], [], 2 );
catch ME
    has_avx2 = false;
    assertTrue( ~isempty(strfind(ME.message, '''use_kernel'' cannot be 2')) ); %#ok<STREMP>
end
if has_avx2
    assertEqual( V_k, V );
else
    assertEqual( V_g, V );
end

%% Multi-frequency mode: struct array with two entries (the second one is twice the first)
ant_m = ant;
ant_m.center_freq = 1e9;
ant_m(2) = ant_m(1);
ant_m(2).e_theta = 2 * ant.e_theta;
ant_m(2).e_phi = 2 * ant.e_phi;
ant_m(2).center_freq = 2e9;
[ MV, MH ] = quadriga_lib.interpolate_pattern( ant_m, az, el, [], [], [], [1e9, 1.5e9, 2e9] );
assertEqual( size(MV), [2, 3, 3] );
assertEqual( size(MH), [2, 3, 3] );
assertElementsAlmostEqual( MV, cat(3, V, 1.5 * V, 2 * V), 'absolute', 1e-12 ); % In phase: linear
assertElementsAlmostEqual( MH, cat(3, H, 1.5 * H, 2 * H), 'absolute', 1e-12 );
MV_d = quadriga_lib.interpolate_pattern( ant_m, az, el );                              % Default: center frequencies
assertEqual( MV_d, MV(:, :, [1, 3]) );
assertEqual( quadriga_lib.interpolate_pattern( ant_m, az, el, [], [], [], [] ), MV_d );
MV_e = quadriga_lib.interpolate_pattern( ant_m, az, el, [2, 1, 2], [], [], 1.5e9 );     % Element indices
assertEqual( MV_e, MV([2, 1, 2], :, 2) );
MV_1 = quadriga_lib.interpolate_pattern( ant, az, el, [], [], [], [1e9, 2e9] );        % 1x1 struct with frequency
assertEqual( MV_1, cat(3, V, V) );

%% Outputs: none, and fewer than the maximum
quadriga_lib.interpolate_pattern( ant, az, el );
assertElementsAlmostEqual( ans, V, 'absolute', 1e-12 );
[ V_2, H_2 ] = quadriga_lib.interpolate_pattern( ant, az, el );
assertElementsAlmostEqual( V_2, V, 'absolute', 1e-12 );
assertElementsAlmostEqual( H_2, H, 'absolute', 1e-12 );
[ ~, ~, dist_3 ] = quadriga_lib.interpolate_pattern( ant_p, az, el );
[ ~, ~, dist_6, ~, ~, gamma_6 ] = quadriga_lib.interpolate_pattern( ant_p, az, el );
assertElementsAlmostEqual( dist_3, dist_6, 'absolute', 1e-12 );
assertElementsAlmostEqual( gamma_6, gamma, 'absolute', 1e-12 );

%% Type handling and shapes: single precision inputs, empty angle input
[ V_s, H_s ] = quadriga_lib.interpolate_pattern( ant, single(az), single(el) );
assertTrue( isa(V_s, 'double') );
assertElementsAlmostEqual( V_s, V, 'absolute', 1e-6 );                                  % Angles rounded to single
assertElementsAlmostEqual( H_s, H, 'absolute', 1e-6 );
[ V_0, ~, dist_0 ] = quadriga_lib.interpolate_pattern( ant, zeros(1, 0), zeros(1, 0) );
assertEqual( size(V_0), [2, 0] );
assertEqual( size(dist_0), [2, 0] );
MV_0 = quadriga_lib.interpolate_pattern( ant_m, zeros(2, 0), zeros(2, 0) );
assertEqual( size(MV_0), [2, 0, 2] );

%% Errors
assert_throws( @() quadriga_lib.interpolate_pattern( ant, az ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.interpolate_pattern( ant, az, el, [], [], [], [], 0, 1 ), ...
    'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.interpolate_pattern( [], az, el, [], [], [], [], [-2, 2], [-1, 1], [3, 1], ...
    [6, 2], [0, pi], 0 ), 'Wrong number of input arguments.' );                          % Separate fields are not accepted
assert_throws( @() out7( ant, az, el ), 'Wrong number of output arguments.' );
assert_throws( @() out3( ant_m, az, el ), 'Multi-frequency mode supports at most 2 outputs' );
assert_throws( @() quadriga_lib.interpolate_pattern( ant, az, el, [0, 1] ), 'cannot be 0 (1-based index)' );
assert_throws( @() quadriga_lib.interpolate_pattern( ant_m([]), az, el ), 'Input ''arrayant'' cannot be empty.' );
assert_throws( @() quadriga_lib.interpolate_pattern( 1, az, el ), 'Input ''arrayant'' must be a struct.' );
ant_bad = ant_m; ant_bad(2).azimuth_grid = 'abc';                          % names the struct array element
assert_throws( @() quadriga_lib.interpolate_pattern( ant_bad, az, el ), 'Input ''arrayant(2).azimuth_grid'' has an unsupported data type.' );
ant_bad = ant; ant_bad.element_position = [ 0.1, -0.2; 0, 0; 0, 0 ];
assert_throws( @() quadriga_lib.interpolate_pattern( ant_bad, az, el ), 'Unknown field ''element_position'' in ''arrayant''.' );
ant_bad = ant_m; ant_bad(1).foo = 1; ant_bad(2).strict = false;            % strict(1) = []: the first element decides
assert_throws( @() quadriga_lib.interpolate_pattern( ant_bad, az, el ), 'Unknown field ''foo'' in ''arrayant''.' );
ant_bad(1).strict = false; ant_bad(2).strict = [];
quadriga_lib.interpolate_pattern( ant_bad, az, el );
ant_bad(1).strict = 'no';
assert_throws( @() quadriga_lib.interpolate_pattern( ant_bad, az, el ), 'arrayant.strict' );
assert_throws( @() quadriga_lib.interpolate_pattern( ant, [], [] ), 'Input ''azimuth'' must have 1 or n_out rows.' ); % C++
assert_throws( @() quadriga_lib.interpolate_pattern( ant, az, el(1:2) ), ...
    'Input ''elevation'' must have the same size as ''azimuth''.' );                   % C++
assert_throws( @() quadriga_lib.interpolate_pattern( ant, az, el, 3 ), '''i_element'' contains an index that is out of range' ); % C++
assert_throws( @() quadriga_lib.interpolate_pattern( ant, az, el, [], [], [], [], 3 ), ...
    'Input ''use_kernel'' must be 0, 1 or 2.' );                                       % C++
assert_throws( @() quadriga_lib.interpolate_pattern( ant_m, az, el, [], [], [], [1e9, NaN] ), ...
    'Input ''freq_new'' must be positive and finite.' );                              % C++, multi-frequency
assert_throws( @() quadriga_lib.interpolate_pattern( ant_m, az, el, [], [], [], [1e9, 0] ), ...
    'Input ''freq_new'' must be positive and finite.' );                              % C++, multi-frequency
assert_throws( @() out0( ant, az, el(1:2) ), 'must have the same size' );                % C++ called with 0 outputs

end

% Call without outputs
function out0(varargin)
quadriga_lib.interpolate_pattern( varargin{:} );
end

% Request one output more than the wrapper allows
function out7(varargin)
[~, ~, ~, ~, ~, ~, ~] = quadriga_lib.interpolate_pattern( varargin{:} ); %#ok<ASGLU>
end

% Request 3 outputs in the multi-frequency mode
function out3(varargin)
[~, ~, ~] = quadriga_lib.interpolate_pattern( varargin{:} ); %#ok<ASGLU>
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
