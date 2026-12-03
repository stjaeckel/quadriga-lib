% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_get_channels_tdl
% MEX interface test for quadriga_lib.get_channels_tdl.
% Scope: argument and output handling, the channel struct array, optional inputs, the corr forms (2D and 3D, real and
% complex), uplink, seeds, error paths, and closed-form LOS and Doppler-shift checks. The fading statistics are tested in the Catch2 suite
% (test_get_channels_tdl.cpp).

%% Basic call: one realisation, one snapshot, one path per table row, delays [1, 1, n_path]
models = { 'TDL-A', 'TDL-B', 'TDL-C', 'TDL-D', 'TDL-E', 'NTN-TDL-A', 'NTN-TDL-B', 'NTN-TDL-C', 'NTN-TDL-D' };
n_path = [ 23, 23, 24, 14, 15, 3, 4, 3, 4 ];
for m = 1 : 9
    chan = quadriga_lib.get_channels_tdl( models{m}, 4, 2, 3.5e9, 1, 1 );
    assertEqual( size( chan ), [ 1, 1 ] );
    assertEqual( chan.name, [ models{m}, '_0' ] );
    assertEqual( size( chan.coeff ), [ 2, 4, n_path(m) ] );
    assertEqual( size( chan.delay ), [ 1, 1, n_path(m) ] );
    assertFalse( isreal( chan.coeff ) );
    assertEqual( numel( chan.path_gain ), n_path(m) );
    assertElementsAlmostEqual( sum( chan.path_gain ), 1, 'absolute', 1e-12 );
    assertEqual( chan.tx_pos, zeros( 3, 1 ) );
    assertEqual( chan.rx_pos, zeros( 3, 1 ) );
end

%% Fixed profiles of TS 38.101-4, TS 36.101 and TS 38.101-5: one path per printed row (LOS rows included), delays in ns
models = { 'TDLA30', 'TDLB100', 'TDLC300', 'TDLC60', 'TDLD30', 'TDLA10', 'TDLD10', 'EPA', 'EVA', 'ETU', 'NTN-TDLA100', 'NTN-TDLC5' };
n_path = [ 12, 12, 12, 12, 11, 16, 11, 7, 9, 9, 3, 3 ];
for m = 1 : 12
    chan = quadriga_lib.get_channels_tdl( models{m}, 2, 2, 3.5e9, 1, 1, NaN );
    assertEqual( chan.name, [ models{m}, '_0' ] );
    assertEqual( size( chan.coeff ), [ 2, 2, n_path(m) ] );
    assertElementsAlmostEqual( sum( chan.path_gain ), 1, 'absolute', 1e-12 );
end
chan = quadriga_lib.get_channels_tdl( 'EPA', 1, 1, 3.5e9, 1, 1, [], [], 0, 0, [], [], [], [], [], [], 32, false, false );
assertElementsAlmostEqual( chan.delay(:), [ 0; 30; 70; 90; 110; 190; 410 ] / 1e9, 'relative', 1e-15 );
assertElementsAlmostEqual( 10 * log10( chan.path_gain(:) ), [ 0; -1; -2; -3; -8; -17.2; -20.8 ], 'absolute', 1e-12 );

% TDLD30 with the 2 x 2 LOS matrix [1 j; 1 -j] of TS 38.101-4, as in the docs: one common phase for all pairs
H = [ 1, 1j; 1, -1j ];
chan = quadriga_lib.get_channels_tdl( 'TDLD30', 2, 2, 3.5e9, 1, 3, [], [], 0, 0, [], H );
los = chan.coeff(:, :, 1) / sqrt( chan.path_gain(1) );
assertElementsAlmostEqual( los, H * los(1, 1), 'absolute', 1e-12 );
assertElementsAlmostEqual( abs( los(1, 1) ), 1, 'absolute', 1e-12 );

%% Realisations, time grid and seeds; realisation i does not depend on n_drop
chan = quadriga_lib.get_channels_tdl( 'TDL-C', 2, 2, 3.5e9, 3, 5, 300e-9, 2e-3, 50 );
assertEqual( size( chan ), [ 1, 3 ] );
assertEqual( chan(3).name, 'TDL-C_2' );
assertEqual( size( chan(1).coeff ), [ 2, 2, 24, 3 ] );
again = quadriga_lib.get_channels_tdl( 'TDL-C', 2, 2, 3.5e9, 1, 5, 300e-9, [2e-3, 1e-3], 50 );
assertElementsAlmostEqual( again.coeff, chan(1).coeff, 'absolute', 1e-12 );
assertTrue( max( abs( chan(2).coeff(:) - chan(1).coeff(:) ) ) > 1e-3 );

%% LOS with kf_dB = Inf against the closed form: sqrt(P) L exp(j (2 pi 0.7 f_D t + phi)), real and complex L
t = [ 0; 1e-3; 2e-3 ];
Ls = { [ 1, 0.5i, -0.8+0.3i; 0.2-0.1i, 1.5, -1i ], [ 1, 2, 3; 4, 5, 6 ] };
P = 10^( -0.02 );
for k = 1 : 2
    L = Ls{k};
    c = quadriga_lib.get_channels_tdl( 'TDL-D', 3, 2, 3.5e9, 1, 3, [NaN, Inf], [2e-3, 1e-3], 40, 0, [], L, ...
        [], [], [], [], 32, false, false );
    assertElementsAlmostEqual( c.path_gain(1, :), P * ones( 1, 3 ), 'relative', 1e-12 );
    h = squeeze( c.coeff(:, :, 1, :) );
    phi = h(1, 1, 1) / ( sqrt( P ) * L(1, 1) );
    assertElementsAlmostEqual( abs( phi ), 1, 'absolute', 1e-12 );
    ref = sqrt( P ) * L .* phi .* reshape( exp( 2i * pi * 0.7 * 40 * t ), 1, 1, 3 );
    assertElementsAlmostEqual( h, ref, 'absolute', 1e-12 );
end

%% Doppler shift: the ratio to the call without it is exp(j 2 pi f_s t), LOS included
a = quadriga_lib.get_channels_tdl( 'TDL-E', 3, 2, 3.5e9, 2, 9, [NaN, 3], [1e-3, 2.5e-4], 30 );
b = quadriga_lib.get_channels_tdl( 'TDL-E', 3, 2, 3.5e9, 2, 9, [NaN, 3], [1e-3, 2.5e-4], 30, -800 );
e = reshape( exp( -2i * pi * 800 * 2.5e-4 * ( 0 : 4 ) ), 1, 1, 1, 5 );
assertElementsAlmostEqual( b(2).coeff, a(2).coeff .* e, 'absolute', 1e-12 );

%% Table inputs: K-factor, beams, window, normalize, n_sin; corr empty
c = quadriga_lib.get_channels_tdl( 'TDL-D', 1, 1, 3.5e9, 1, 1, [NaN, 20] );
assertElementsAlmostEqual( 10 * log10( c.path_gain(1) / sum( c.path_gain(2:end) ) ), 20, 'absolute', 1e-9 );
c = quadriga_lib.get_channels_tdl( 'TDL-C', 1, 1, 3.5e9, 1, 1, [], [], 0, 0, [], [], 60 );
assertEqual( size( c.coeff, 3 ), 6 );                                           % Tx and Rx beams differ in TDL-C
c = quadriga_lib.get_channels_tdl( 'TDL-C', 1, 1, 3.5e9, 1, 1, [], [], 0, 0, [], [], [], 60 );
assertEqual( size( c.coeff, 3 ), 3 );
c = quadriga_lib.get_channels_tdl( 'TDL-C', 1, 1, 3.5e9, 1, 1, [], [], 0, 0, [], [], 60, [], [-100, NaN, 0] );
assertEqual( size( c.coeff, 3 ), 4 );
c = quadriga_lib.get_channels_tdl( 'TDL-A', 1, 1, 28e9 );
assertEqual( c.center_freq, 28e9 );
c = quadriga_lib.get_channels_tdl( 'TDL-A', 1, 1, 3.5e9, 1, 1, [], [], 0, 0, [], [], [], [], [], [0, 200e-9], 32, false, false );
assertTrue( size( c.coeff, 3 ) < 23 );
assertTrue( all( c.delay(:) <= 200e-9 ) );
assertTrue( sum( c.path_gain ) < 3.47 );
c = quadriga_lib.get_channels_tdl( 'TDL-A', 2, 2, 3.5e9, 1, 1, [], 1e-3, 100, 0, [], [], [], [], [], [], 1 );
assertElementsAlmostEqual( abs( c.coeff(:, :, :, 2) ), abs( c.coeff(:, :, :, 1) ), 'absolute', 1e-12 );   % One wave
a = quadriga_lib.get_channels_tdl( 'TDL-A', 2, 2, 3.5e9, 1, 1, [], 1e-3, 100 );
b = quadriga_lib.get_channels_tdl( 'TDL-A', 2, 2, 3.5e9, 1, 1, [], 1e-3, 100, 0, [], [], [], [], [], [], 32 );
assertElementsAlmostEqual( a.coeff, b.coeff, 'absolute', 1e-14 );                                       % Default: 32 waves

%% corr: the identity gives the channel without corr; a real matrix and the same as a complex 3D array give the same
% channel; one slice per path with an unused LOS slice; corr changes the fading paths, not the LOS path
ref = quadriga_lib.get_channels_tdl( 'TDL-D', 2, 2, 3.5e9, 2, 3, [], 1e-3, 20 );
R = [ 1, 0.5, 0.2, 0.1; 0.5, 1, 0.3, 0.2; 0.2, 0.3, 1, 0.4; 0.1, 0.2, 0.4, 1 ];
c = quadriga_lib.get_channels_tdl( 'TDL-D', 2, 2, 3.5e9, 2, 3, [], 1e-3, 20, 0, eye(4) );
assertElementsAlmostEqual( c(2).coeff, ref(2).coeff, 'absolute', 1e-12 );
c = quadriga_lib.get_channels_tdl( 'TDL-D', 2, 2, 3.5e9, 2, 3, [], 1e-3, 20, 0, complex( eye(4) ) );
assertElementsAlmostEqual( c(2).coeff, ref(2).coeff, 'absolute', 1e-12 );
a = quadriga_lib.get_channels_tdl( 'TDL-D', 2, 2, 3.5e9, 2, 3, [], 1e-3, 20, 0, R );
b = quadriga_lib.get_channels_tdl( 'TDL-D', 2, 2, 3.5e9, 2, 3, [], 1e-3, 20, 0, complex( R ) );
assertElementsAlmostEqual( a(2).coeff, b(2).coeff, 'absolute', 1e-12 );
assertElementsAlmostEqual( a(2).coeff(:, :, 1, :), ref(2).coeff(:, :, 1, :), 'absolute', 1e-12 );
assertTrue( max( abs( reshape( a(2).coeff(:, :, 2:end, :) - ref(2).coeff(:, :, 2:end, :), [], 1 ) ) ) > 1e-3 );
Rp = repmat( complex( R ), [1, 1, 14] );
Rp(:, :, 1) = 0;
c = quadriga_lib.get_channels_tdl( 'TDL-D', 2, 2, 3.5e9, 2, 3, [], 1e-3, 20, 0, Rp );
assertElementsAlmostEqual( c(2).coeff, a(2).coeff, 'absolute', 1e-12 );

%% corr in closed form: R = [1, r; conj(r), 1] has the root L = [a, b r / |r|; b conj(r) / |r|, a] with
% a, b = (sqrt(1 + |r|) +- sqrt(1 - |r|)) / 2; each path with corr is L times the same path without it
r = 0.3 + 0.4i;
m = abs( r );
a = ( sqrt( 1 + m ) + sqrt( 1 - m ) ) / 2;
b = ( sqrt( 1 + m ) - sqrt( 1 - m ) ) / 2;
L2 = [ a, b * r / m; b * conj( r ) / m, a ];
x = quadriga_lib.get_channels_tdl( 'TDL-A', 1, 2, 3.5e9, 1, 14, [], 2e-3, 40 );
y = quadriga_lib.get_channels_tdl( 'TDL-A', 1, 2, 3.5e9, 1, 14, [], 2e-3, 40, 0, [ 1, r; conj( r ), 1 ] );
for s = 1 : 3
    assertElementsAlmostEqual( squeeze( y.coeff(:, 1, :, s) ), L2 * squeeze( x.coeff(:, 1, :, s) ), 'absolute', 1e-12 );
end

%% Uplink: the transposed downlink, same name; n_tx, n_rx and los_matrix describe the downlink
L = [ 1, 0.5i, -0.8+0.3i; 0.2-0.1i, 1.5, -1i ];
dl = quadriga_lib.get_channels_tdl( 'TDL-E', 3, 2, 3.5e9, 2, 9, [], 1e-3, 20, 50, [], L );
ul = quadriga_lib.get_channels_tdl( 'TDL-E', 3, 2, 3.5e9, 2, 9, [], 1e-3, 20, 50, [], L, [], [], [], [], 32, true );
for d = 1 : 2
    assertEqual( ul(d).name, dl(d).name );
    assertEqual( size( ul(d).coeff ), [ 3, 2, 15, 2 ] );
    assertElementsAlmostEqual( ul(d).coeff, permute( dl(d).coeff, [2, 1, 3, 4] ), 'absolute', 1e-14 );
    assertEqual( ul(d).delay, dl(d).delay );
end

%% Defaults and outputs: model only (1 x 1 ports, 3.5 GHz, random seed); a call with 0 outputs sets ans
c = quadriga_lib.get_channels_tdl( 'TDL-A' );
assertEqual( size( c.coeff ), [ 1, 1, 23 ] );
assertEqual( c.center_freq, 3.5e9 );
c2 = quadriga_lib.get_channels_tdl( 'TDL-A' );
assertTrue( max( abs( c2.coeff(:) - c.coeff(:) ) ) > 1e-3 );
c = quadriga_lib.get_channels_tdl( 'TDL-B', 2, 2, 3.5e9, 1, 4 );
quadriga_lib.get_channels_tdl( 'TDL-B', 2, 2, 3.5e9, 1, 4 );
assertEqual( ans.coeff, c.coeff );

%% Other numeric classes and a transposed vector: the same channels
c = quadriga_lib.get_channels_tdl( 'TDL-D', 3, 2, 3.5e9, 2, 7, [], [0.25, 0.125], 10, 5, [], L );
c2 = quadriga_lib.get_channels_tdl( 'TDL-D', int32(3), uint8(2), single(3.5e9), int32(2), int32(7), [], ...
    single([0.25; 0.125]), single(10), int8(5), [], single(L) );
assertEqual( size( c2 ), [ 1, 2 ] );
assertElementsAlmostEqual( c2(2).coeff, c(2).coeff, 'absolute', 1e-6 );

%% Errors
assert_throws( @() quadriga_lib.get_channels_tdl(), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.get_channels_tdl( 'TDL-A', 1, 1, 3.5e9, 1, 1, [], [], 0, 0, [], [], [], [], [], [], 32, ...
    false, true, 1 ), 'Wrong number of input arguments.' );
assert_throws( @() out2( 'TDL-A' ), 'Wrong number of output arguments.' );
assert_throws( @() quadriga_lib.get_channels_tdl( 5 ), 'Input ''model'' must be a string' );
assert_throws( @() quadriga_lib.get_channels_tdl( 'TDL-A', -1 ), 'Input ''n_tx'' must be a non-negative integer.' );
assert_throws( @() quadriga_lib.get_channels_tdl( 'TDL-A', 1, 1, 3.5e9, 1, 1.5 ), ...
    'Input ''seed'' must be -1 or a non-negative integer.' );
assert_throws( @() quadriga_lib.get_channels_tdl( 'TDL-A', 1, 1, 3.5e9, 1, 1, [], [], 0, 0, [], [], [], [], [], [], 1.5 ), ...
    'Input ''n_sin'' must be a non-negative integer.' );
assert_throws( @() quadriga_lib.get_channels_tdl( 'CDL-A' ), ...
    ['Input ''model'' must be one of ''TDL-A'', ''TDL-B'', ''TDL-C'', ''TDL-D'', ''TDL-E'', ''NTN-TDL-A'', ''NTN-TDL-B'', ', ...
    '''NTN-TDL-C'', ''NTN-TDL-D'', ''TDLA30'', ''TDLB100'', ''TDLC300'', ''TDLC60'', ''TDLD30'', ''TDLA10'', ''TDLD10'', ', ...
    '''EPA'', ''EVA'', ''ETU'', ''NTN-TDLA100'', ''NTN-TDLC5''.'] );                                          % C++
assert_throws( @() quadriga_lib.get_channels_tdl( 'TDL-A', 0 ), 'Input ''n_tx'' must be at least 1.' );              % C++
assert_throws( @() quadriga_lib.get_channels_tdl( 'TDL-A', 1, 1, 3.5e9, 1, 1, [], [], -1 ), ...
    'Input ''max_doppler'' must be finite and >= 0.' );                                                         % C++
assert_throws( @() quadriga_lib.get_channels_tdl( 'TDL-A', 1, 1, 3.5e9, 1, 1, [], [], 0, 0, eye(2) ), ...
    'Input ''corr'' must be empty or of size [1, 1, 1] or [1, 1, 23] (port pairs, paths).' );                   % C++
Rp(1, 2, 1) = 1; Rp(2, 1, 1) = 1;
assert_throws( @() quadriga_lib.get_channels_tdl( 'TDL-D', 2, 2, 3.5e9, 1, 1, [], [], 0, 0, Rp ), ...
    'Entry 1: Input ''corr'' must be positive semidefinite' );                                                  % 1-based
assert_throws( @() quadriga_lib.get_channels_tdl( 'TDL-A', 3, 2, 3.5e9, 1, 1, [], [], 0, 0, [], L ), ...
    'Input ''los_matrix'' must be empty for ''TDL-A'', which has no LOS path.' );                               % C++
assert_throws( @() quadriga_lib.get_channels_tdl( 'TDL-D', 2, 3, 3.5e9, 1, 1, [], [], 0, 0, [], L ), ...
    'Input ''los_matrix'' must be empty or of size [n_rx, n_tx].' );                                            % C++
assert_throws( @() quadriga_lib.get_channels_tdl( 'TDL-A', 1, 1, 3.5e9, 1, 1, [NaN, 3] ), ...
    'Input ''ds_kf'' must not set ''kf_dB'' for ''TDL-A'', which has no LOS path.' );                          % C++
assert_throws( @() quadriga_lib.get_channels_tdl( 'TDL-A', 1, 1, 3.5e9, 1, 1, [], [], 0, 0, [], [], [], [], [10, NaN, 0] ), ...
    'Input ''beam_dir_deg'' gives a Tx direction, but ''tx_beam_deg'' is empty.' );                            % C++
assert_throws( @() quadriga_lib.get_channels_tdl( 'TDLA30', 1, 1, 3.5e9, 1, 1, 30e-9 ), ...
    'Input ''ds_kf'' must not set ''ds'' for ''TDLA30'', which keeps its printed delays.' );                  % C++
assert_throws( @() quadriga_lib.get_channels_tdl( 'TDLD10', 1, 1, 3.5e9, 1, 1, [NaN, 12] ), ...
    'Input ''ds_kf'' must not set ''kf_dB'' for ''TDLD10'', which keeps its printed powers.' );               % C++
assert_throws( @() quadriga_lib.get_channels_tdl( 'EVA', 1, 1, 3.5e9, 1, 1, [], [], 0, 0, [], [], [], [30, 10] ), ...
    'Input ''rx_beam_deg'' must be empty for ''EVA'', which has no angles.' );                                 % C++

end

% Request 2 outputs so that the output-count guard fires
function out2(varargin)
[~, ~] = quadriga_lib.get_channels_tdl( varargin{:} ); %#ok<ASGLU>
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
