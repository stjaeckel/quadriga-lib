% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_get_channels_cdl
% MEX interface test for quadriga_lib.get_channels_cdl.
% Scope: argument and output handling, the channel struct array, optional inputs, uplink, seeds, error paths, and one
% closed-form LOS check. The channels are tested in the Catch2 suite (test_get_channels_cdl.cpp).

%% Setup: a BS with four slanted elements, a cross-polarized UT and an isotropic element
bs = quadriga_lib.generate_antenna( '3gpp', 10, 3.5e9, [], [2, 1, 1, 1], [], [3, 1] );
ut = quadriga_lib.generate_antenna( 'xpol', 10 );
iso = quadriga_lib.generate_antenna( 'iso', 10 );

%% Basic call: one realisation, one snapshot, one path per table row
models = { 'CDL-A', 'CDL-B', 'CDL-C', 'CDL-D', 'CDL-E', 'NTN-CDL-A', 'NTN-CDL-B', 'NTN-CDL-C', 'NTN-CDL-D' };
n_path = [ 23, 23, 24, 14, 15, 3, 4, 3, 4 ];
for m = 1 : 9
    chan = quadriga_lib.get_channels_cdl( bs, ut, models{m}, 3.5e9, 1, 1 );
    assertEqual( size( chan ), [ 1, 1 ] );
    assertEqual( chan.name, [ models{m}, '_0' ] );
    assertEqual( size( chan.coeff ), [ 2, 4, n_path(m) ] );
    assertEqual( size( chan.delay ), [ 2, 4, n_path(m) ] );
    assertFalse( isreal( chan.coeff ) );
    assertEqual( numel( chan.path_gain ), n_path(m) );
    assertElementsAlmostEqual( sum( chan.path_gain ), 1, 'absolute', 1e-12 );
    assertEqual( size( chan.path_angles ), [ n_path(m), 4 ] );
end

%% NTN-CDL-C at a satellite elevation of 70 degrees: all EOD -70 degrees, all EOA 20 degrees higher than in the table
c0 = quadriga_lib.get_channels_cdl( iso, iso, 'NTN-CDL-C', 3.5e9, 1, 1 );
c1 = quadriga_lib.get_channels_cdl( iso, iso, 'NTN-CDL-C', 3.5e9, 1, 1, [], [], [], [], [], [], [], [NaN, NaN, -70] );
assertElementsAlmostEqual( c1.path_angles(:, 2), -70 * pi / 180 * ones( 3, 1 ), 'absolute', 1e-14 );
assertElementsAlmostEqual( c1.path_angles(:, 4), c0.path_angles(:, 4) + 20 * pi / 180, 'absolute', 1e-14 );
assertElementsAlmostEqual( c1.path_angles(1, 4), 70 * pi / 180, 'absolute', 1e-14 );
% 30 degrees: the EOA 20 degrees lower; 'keeplos' with a ZSA request: the LOS at 30 degrees; a given EOA mean is final
c2 = quadriga_lib.get_channels_cdl( iso, iso, 'NTN-CDL-C', 3.5e9, 1, 1, [], [], [], [], [], [], [], [NaN, NaN, -30] );
assertElementsAlmostEqual( c2.path_angles(:, 4), c0.path_angles(:, 4) - 20 * pi / 180, 'absolute', 1e-14 );
c3 = quadriga_lib.get_channels_cdl( iso, iso, 'NTN-CDL-C', 3.5e9, 1, 1, [], [], [], [], [], [], [NaN, NaN, NaN, 2], ...
    [NaN, NaN, -30], [], {'normalize', 'keeplos'} );
assertElementsAlmostEqual( c3.path_angles(1, 4), 30 * pi / 180, 'absolute', 1e-12 );
m1 = quadriga_lib.get_channels_cdl( iso, iso, 'NTN-CDL-C', 3.5e9, 1, 1, [], [], [], [], [], [], [], [NaN, NaN, -70, 35] );
m2 = quadriga_lib.get_channels_cdl( iso, iso, 'NTN-CDL-C', 3.5e9, 1, 1, [], [], [], [], [], [], [], [NaN, NaN, NaN, 35] );
assertElementsAlmostEqual( m1.path_angles(:, 4), m2.path_angles(:, 4), 'absolute', 1e-14 );

%% Realisations, time grid and seeds; realisation i does not depend on n_drop
chan = quadriga_lib.get_channels_cdl( bs, ut, 'CDL-C', 3.5e9, 3, 5, 300e-9, 2e-3, [], [10, 0, 0] );
assertEqual( size( chan ), [ 1, 3 ] );
assertEqual( chan(3).name, 'CDL-C_2' );
assertEqual( size( chan(1).coeff ), [ 2, 4, 24, 3 ] );
assertElementsAlmostEqual( chan(1).rx_pos, [ 0, 0.01, 0.02; 0, 0, 0; 0, 0, 0 ], 'absolute', 1e-15 );
again = quadriga_lib.get_channels_cdl( bs, ut, 'CDL-C', 3.5e9, 1, 5, 300e-9, [2e-3, 1e-3], [], [10; 0; 0] );
assertElementsAlmostEqual( again.coeff, chan(1).coeff, 'absolute', 1e-12 );
assertTrue( max( abs( chan(2).coeff(:) - chan(1).coeff(:) ) ) > 1e-3 );

%% LOS of CDL-D with co-located isotropic elements against the closed form
pdB = [ -0.2, -13.5, -18.8, -21, -22.8, -17.9, -20.1, -21.9, -22.9, -27.8, -23.6, -24.8, -30, -27.7 ];
P = 10^( 0.1 * pdB(1) ) / sum( 10.^( 0.1 * pdB ) );
v = [ 3, -4, 2 ];
chan = quadriga_lib.get_channels_cdl( iso, iso, 'CDL-D', 2e9, 1, 3, [], [2e-3, 1e-3], [], v );
h = squeeze( chan.coeff(1, 1, 1, :) );
assertElementsAlmostEqual( abs( h ), sqrt( P ) * ones( 3, 1 ), 'relative', 1e-9 );
u = [ -cosd( 8.5 ), 0, sind( 8.5 ) ];
k0 = 2 * pi * 2e9 / 299792458;
assertElementsAlmostEqual( h / h(1), exp( 1j * k0 * ( u * v' ) * [ 0; 1e-3; 2e-3 ] ), 'absolute', 1e-9 );

%% Angle inputs: K-factor, LOS direction kept, window
c = quadriga_lib.get_channels_cdl( iso, iso, 'CDL-D', 3.5e9, 1, 1, [NaN, 20] );
assertElementsAlmostEqual( 10 * log10( c.path_gain(1) / sum( c.path_gain(2:end) ) ), 20, 'absolute', 1e-9 );
c0 = quadriga_lib.get_channels_cdl( iso, iso, 'CDL-D', 3.5e9, 1, 1 );
c = quadriga_lib.get_channels_cdl( iso, iso, 'CDL-D', 3.5e9, 1, 1, [], [], [], [], [], [], 5, [], [], {'normalize', 'keeplos'} );
assertElementsAlmostEqual( c.path_angles(1, :), c0.path_angles(1, :), 'absolute', 1e-12 );
c = quadriga_lib.get_channels_cdl( iso, iso, 'CDL-D', 3.5e9, 1, 1, [], [], [], [], [], [], [], [NaN, NaN, NaN, 20] );
assertElementsAlmostEqual( c.path_angles(:, 1:3), c0.path_angles(:, 1:3), 'absolute', 1e-12 );
assertTrue( max( abs( c.path_angles(:, 4) - c0.path_angles(:, 4) ) ) > 0.01 );
b0 = quadriga_lib.get_channels_cdl( bs, ut, 'CDL-B', 3.5e9, 1, 1, [], [], [], [], [], [], 5 );
b1 = quadriga_lib.get_channels_cdl( bs, ut, 'CDL-B', 3.5e9, 1, 1, [], [], [], [], [], [], 5, [], [], {'normalize', 'scale'} );
assertTrue( max( abs( b1.coeff(:) - b0.coeff(:) ) ) > 1e-3 );                   % 'scale': other ray offsets
c = quadriga_lib.get_channels_cdl( iso, iso, 'CDL-A', 3.5e9, 1, 1, [], [], [], [], [], [], [], [], [0, 200e-9], {} );
assertTrue( sum( c.path_gain ) > 1.5 );                                         % without 'normalize': table powers
assertTrue( size( c.coeff, 3 ) < 23 );
assertTrue( all( c.delay(:) <= 200e-9 ) );

%% Uplink: the transposed downlink with the ends swapped, same name
dl = quadriga_lib.get_channels_cdl( bs, ut, 'CDL-B', 3.5e9, 2, 9, [], 1e-3, [1, 2, 0], [0, -3, 1], [0.1, -0.2, 0.3], [0, 0, 1.2] );
ul = quadriga_lib.get_channels_cdl( bs, ut, 'CDL-B', 3.5e9, 2, 9, [], 1e-3, [1, 2, 0], [0, -3, 1], [0.1, -0.2, 0.3], [0, 0, 1.2], ...
    [], [], [], {'uplink', 'normalize'} );
assertElementsAlmostEqual( dl(1).tx_pos(:, 2), [1e-3; 2e-3; 0], 'absolute', 1e-15 );
assertEqual( dl(1).tx_orientation(:, 1), [0.1; -0.2; 0.3] );
assertEqual( dl(1).rx_orientation(:, 1), [0; 0; 1.2] );
for d = 1 : 2
    assertEqual( ul(d).name, dl(d).name );
    assertEqual( ul(d).tx_pos, dl(d).rx_pos );
    assertEqual( size( ul(d).coeff ), [ 4, 2, 23, 2 ] );
    assertElementsAlmostEqual( ul(d).coeff, permute( dl(d).coeff, [2, 1, 3, 4] ), 'absolute', 1e-14 );
    assertEqual( ul(d).path_angles(:, [3, 4, 1, 2], :), dl(d).path_angles );
end

%% Defaults and outputs: model only (3.5 GHz, random seed); a call with 0 outputs sets ans
c = quadriga_lib.get_channels_cdl( bs, ut, 'CDL-A' );
assertEqual( size( c.coeff ), [ 2, 4, 23 ] );
assertEqual( c.center_freq, 3.5e9 );
c2 = quadriga_lib.get_channels_cdl( bs, ut, 'CDL-A' );
assertTrue( max( abs( c2.coeff(:) - c.coeff(:) ) ) > 1e-3 );
c = quadriga_lib.get_channels_cdl( bs, ut, 'CDL-B', 3.5e9, 1, 4 );
quadriga_lib.get_channels_cdl( bs, ut, 'CDL-B', 3.5e9, 1, 4 );
assertEqual( ans.coeff, c.coeff );

%% Other numeric classes and a transposed vector: the same channels
c = quadriga_lib.get_channels_cdl( bs, ut, 'CDL-C', 3.5e9, 2, 7, [], [0.25, 0.125], [], [10, 0, 0] );
c2 = quadriga_lib.get_channels_cdl( bs, ut, 'CDL-C', single(3.5e9), int32(2), int32(7), [], single([0.25; 0.125]), [], ...
    single([10; 0; 0]) );
assertEqual( size( c2 ), [ 1, 2 ] );
assertElementsAlmostEqual( c2(2).coeff, c(2).coeff, 'absolute', 1e-12 );
assertElementsAlmostEqual( c2(2).rx_pos, c(2).rx_pos, 'absolute', 1e-15 );

%% Spatial correlation: second output, complex [n_pair, n_pair, n_path]; one and two outputs give the same channels
c1 = quadriga_lib.get_channels_cdl( bs, ut, 'CDL-D', 3.5e9, 1, 4, [], 2e-3, [], [3, 0, 0] );
[ c2, corr ] = quadriga_lib.get_channels_cdl( bs, ut, 'CDL-D', 3.5e9, 1, 4, [], 2e-3, [], [3, 0, 0] );
assertEqual( size( corr ), [ 8, 8, 14 ] );
assertElementsAlmostEqual( c2.coeff, c1.coeff, 'absolute', 1e-14 );
assertElementsAlmostEqual( corr, conj( permute( corr, [2, 1, 3] ) ), 'absolute', 1e-14 );
% LOS slice: vec(l) vec(l)' with l from the line of the docs
l = c2.coeff(:,:,1,1) / sqrt( c2.path_gain(1,1) );
assertElementsAlmostEqual( corr(:,:,1), l(:) * l(:)', 'absolute', 1e-12 );
% Uplink and another seed: the same corr; the TDL of the same letter takes corr and l
[ ~, corr_ul ] = quadriga_lib.get_channels_cdl( bs, ut, 'CDL-D', 3.5e9, 1, 5, [], [], [], [], [], [], [], [], [], {'uplink', 'normalize'} );
assertElementsAlmostEqual( corr_ul, corr, 'absolute', 1e-12 );
t = quadriga_lib.get_channels_tdl( 'TDL-D', 4, 2, 3.5e9, 2, 1, [], [], 0, 0, corr, l );
assertEqual( size( t(1).coeff ), [ 2, 4, 14 ] );

%% Errors
assert_throws( @() quadriga_lib.get_channels_cdl( iso, iso ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.get_channels_cdl( iso, iso, 'CDL-A', 3.5e9, 1, 1, [], [], [], [], [], [], [], [], [], ...
    [], 1 ), 'Wrong number of input arguments.' );
assert_throws( @() out3( iso, iso, 'CDL-A' ), 'Wrong number of output arguments.' );
assert_throws( @() quadriga_lib.get_channels_cdl( iso, iso, 5 ), 'Input ''model'' must be a string' );
assert_throws( @() quadriga_lib.get_channels_cdl( [iso, iso], iso, 'CDL-A' ), 'Input ''tx_array'' must be a 1x1 struct.' );
assert_throws( @() quadriga_lib.get_channels_cdl( iso, iso, 'CDL-A', 3.5e9, -1 ), ...
    'Input ''n_drop'' must be a non-negative integer.' );
assert_throws( @() quadriga_lib.get_channels_cdl( iso, iso, 'CDL-A', 3.5e9, 1, 1.5 ), ...
    'Input ''seed'' must be -1 or a non-negative integer.' );
assert_throws( @() quadriga_lib.get_channels_cdl( iso, iso, 'TDL-A' ), ...
    ['Input ''model'' must be one of ''CDL-A'', ''CDL-B'', ''CDL-C'', ''CDL-D'', ''CDL-E'', ''NTN-CDL-A'', ', ...
    '''NTN-CDL-B'', ''NTN-CDL-C'', ''NTN-CDL-D''.'] );                                                       % C++
assert_throws( @() quadriga_lib.get_channels_cdl( iso, iso, 'NTN-CDL-C', 3.5e9, 1, 1, [], [], [], [], [], [], [], [NaN, NaN, 0] ), ...
    'Input ''mean_deg'' must hold an EOD in [-90, 0) deg for ''NTN-CDL-C'': minus the satellite elevation, which must be in (0, 90] deg.' ); % C++
assert_throws( @() quadriga_lib.get_channels_cdl( iso, iso, 'CDL-A', 0 ), 'Input ''center_freq'' must be finite and > 0.' );     % C++
assert_throws( @() quadriga_lib.get_channels_cdl( iso, iso, 'CDL-A', 3.5e9, 0 ), 'Input ''n_drop'' must be at least 1.' );   % C++
assert_throws( @() quadriga_lib.get_channels_cdl( iso, iso, 'CDL-A', 3.5e9, 1, 1, [NaN, 3] ), ...
    'Input ''ds_kf'' must not set ''kf_dB'' for ''CDL-A'', which has no LOS path.' );                          % C++
assert_throws( @() quadriga_lib.get_channels_cdl( iso, iso, 'CDL-A', 3.5e9, 1, 1, [], [], [], [1, 2] ), ...
    'Input ''rx_velocity'' must be empty or hold 3 finite values, [3, 1] or [1, 3].' );                         % C++
assert_throws( @() quadriga_lib.get_channels_cdl( iso, iso, 'CDL-A', 3.5e9, 1, 1, [], [], [], [], [], [], [], [], [], ...
    {'normalize', 'keeplos'} ), 'Flag ''keeplos'' cannot be set for ''CDL-A'', which has no LOS path.' );            % C++

end

% Request 3 outputs so that the output-count guard fires
function out3(varargin)
[~, ~, ~] = quadriga_lib.get_channels_cdl( varargin{:} ); %#ok<ASGLU>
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
