% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_spatial_correlation
% MEX interface test for quadriga_lib.spatial_correlation.
% Scope: argument handling, the output size, optional inputs, the use as corr of get_channels_tdl, other numeric
% classes, and error paths. The values are tested in the Catch2 suite (test_spatial_correlation.cpp).

%% Basic call: 2 BS ports and 2 UT ports, R_BS (x) R_UT, pair index i_ut + 2 (i_bs - 1)
R = quadriga_lib.spatial_correlation( 2, 2, 0.6, 0.3 );
assertEqual( size( R ), [ 4, 4 ] );
assertElementsAlmostEqual( real( R ), kron( [1, 0.6; 0.6, 1], [1, 0.3; 0.3, 1] ), 'absolute', 1e-14 );
assertElementsAlmostEqual( imag( R ), zeros( 4 ), 'absolute', 0 );

%% Optional inputs: [vertical, horizontal], gamma, defaults and []
R = quadriga_lib.spatial_correlation( [1, 2], [2, 1], [0, 0.5], [0.7, 0] );
assertElementsAlmostEqual( real( R ), kron( [1, 0.5; 0.5, 1], [1, 0.7; 0.7, 1] ), 'absolute', 1e-14 );
R = quadriga_lib.spatial_correlation( [1, 1, 2], 1, [], [], 0.4 );
assertElementsAlmostEqual( real( R ), [1, -0.4; -0.4, 1], 'absolute', 1e-14 );
assertElementsAlmostEqual( real( quadriga_lib.spatial_correlation( [], [] ) ), 1, 'absolute', 0 );
assertElementsAlmostEqual( real( quadriga_lib.spatial_correlation( 3, 2, [], [], [] ) ), eye( 6 ), 'absolute', 0 );
assertElementsAlmostEqual( real( quadriga_lib.spatial_correlation( 3, 2 ) ), eye( 6 ), 'absolute', 0 );

%% Outputs: a call with 0 outputs sets ans; the matrix is the corr input of get_channels_tdl
R = quadriga_lib.spatial_correlation( [4, 1, 2], [1, 1, 2], 0.9, 0.9, 0.3 );
quadriga_lib.spatial_correlation( [4, 1, 2], [1, 1, 2], 0.9, 0.9, 0.3 );
assertEqual( ans, R );
assertEqual( size( R ), [ 16, 16 ] );
c = quadriga_lib.get_channels_tdl( 'TDL-A', 8, 2, 3.5e9, 1, 1, [], [], [], [], R );
assertEqual( size( c.coeff ), [ 2, 8, 23 ] );

%% Other numeric classes and a transposed vector: the same matrix
R2 = quadriga_lib.spatial_correlation( int32([4; 1; 2]), uint8([1, 1, 2]), single(0.9), 0.9, single(0.3) );
assertElementsAlmostEqual( R2, R, 'absolute', 1e-7 );

%% Errors
assert_throws( @() quadriga_lib.spatial_correlation( 1 ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.spatial_correlation( 1, 1, [], [], 0, 1 ), 'Wrong number of input arguments.' );
assert_throws( @() out2( 1, 1 ), 'Wrong number of output arguments.' );
assert_throws( @() quadriga_lib.spatial_correlation( -1, 1 ), 'Entries in ''bs_ports'' must be non-negative integers.' );
assert_throws( @() quadriga_lib.spatial_correlation( [1, 1, 3], 1 ), ...
    'Input ''bs_ports'' must hold at most 3 entries {M_P, N_P, P}, with P = 1 or 2.' );                        % C++
assert_throws( @() quadriga_lib.spatial_correlation( 2, 1, 1.5 ), 'Input ''alpha'' must be empty or hold 1 or 2 values in [0, 1].' );
assert_throws( @() quadriga_lib.spatial_correlation( 2, 2, [], [0.1, 0.2, 0.3] ), ...
    'Input ''beta'' must be empty or hold 1 or 2 values in [0, 1].' );
assert_throws( @() quadriga_lib.spatial_correlation( [1, 1, 2], 1, [], [], 2 ), 'Input ''gamma'' must be finite and in [-1, 1].' );

end

% Request 2 outputs so that the output-count guard fires
function out2(varargin)
[~, ~] = quadriga_lib.spatial_correlation( varargin{:} ); %#ok<ASGLU>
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
