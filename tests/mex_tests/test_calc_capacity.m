% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_calc_capacity
% MEX interface test for quadriga_lib.calc_capacity.
% Scope: the two input forms, argument and output handling, the 1-based index, flags, sizes, error paths.
% The rates themselves are tested in the Catch2 suite (test_calc_capacity.cpp).

%% Setup: SISO channels with one path; Rx node 1 served by Tx node 1, interfered by Tx node 2
h = 3e-6 - 4e-6j;                                                               % |h|^2 = 2.5e-11
g = 1e-6 + 0.5e-6j;
B = 1e6;
rho = @( P, NF ) 10 .^ ( ( P - ( -174 + 10 * log10(B) + NF ) ) / 10 );
c = struct( 'coeff', { complex(h), complex(g) }, 'delay', { 0, 0 } );          % 1x2 struct array
ind = uint64( [ 1, 2; 1, 1; 1, 1; 1, 1; 1, 1 ] );                               % 1-based
cu = struct( 'coeff', complex(0.6 - 0.8j), 'delay', 0 );                          % |h|^2 = 1
c_in = c;
grid = [ -0.4, 0, 0.3 ];

%% Channel form: defaults as omitted and []
rate = quadriga_lib.calc_capacity( cu, grid, B );
assertEqual( size(rate), [3, 1] );
assertTrue( isa(rate, 'double') && isreal(rate) );
assertElementsAlmostEqual( rate, log2(11) * ones(3, 1), 'relative', 1e-6 );
assertEqual( quadriga_lib.calc_capacity( cu, grid, B, [], [], [], [], [] ), rate );
assertEqual( quadriga_lib.calc_capacity( cu, grid, B, {}, [], 10, [], 9 ), rate );
assertElementsAlmostEqual( quadriga_lib.calc_capacity( c(1), grid, B, 'normalize' ), rate, 'relative', 1e-6 );
assertElementsAlmostEqual( quadriga_lib.calc_capacity( c(1), grid, B ), log2( 1 + 10 * abs(h)^2 ) * ones(3, 1), 'relative', 1e-6 );
assertEqual( c, c_in );

%% Optional inputs reach their arguments
ref = log2( 1 + rho(20, 7) * abs(h)^2 / ( 1 + rho(15, 7) * abs(g)^2 ) );
rate = quadriga_lib.calc_capacity( c, 0, B, 'waterfill', ind, [], [20, 15], 7 );
assertElementsAlmostEqual( rate, ref, 'relative', 1e-6 );
rate = quadriga_lib.calc_capacity( c, 0, B, {'waterfill', 'blind'}, double(ind), [], [20; 15], 7 );
assertElementsAlmostEqual( rate, ref, 'relative', 1e-6 );
assertElementsAlmostEqual( quadriga_lib.calc_capacity( cu, 0, B, [], [], 7 ), log2( 1 + 10^0.7 ), 'relative', 1e-6 );
assertEqual( quadriga_lib.calc_capacity( c(1), 0, B, [], [], [], 20, [] ), ...                       % NF [] = 9 dB
    quadriga_lib.calc_capacity( c(1), 0, B, [], [], [], 20, 9 ) );
rate = quadriga_lib.calc_capacity( c, 0, B, [], [], [], 20 );                   % Two Rx nodes, no interference
assertEqual( size(rate), [1, 1, 2] );
assertElementsAlmostEqual( rate(:), log2( 1 + rho(20, 9) * abs( [h; g] ).^2 ), 'relative', 1e-6 );

%% Frequency-response form: a cell array, one numeric array, real input
hm = { repmat( complex(h), [1, 1, 4, 2] ), repmat( complex(g), [1, 1, 4, 2] ) };
rate = quadriga_lib.calc_capacity( hm, B, [], ind, [], [20, 15], 7 );
assertEqual( size(rate), [4, 2] );
assertElementsAlmostEqual( rate, ref * ones(4, 2), 'relative', 1e-10 );
assertElementsAlmostEqual( quadriga_lib.calc_capacity( hm{1}, [], 'normalize' ), log2(11) * ones(4, 2), 'relative', 1e-10 );
assertElementsAlmostEqual( quadriga_lib.calc_capacity( ones(2, 2, 3), [], [], [], 0 ), log2(3) * ones(3, 1), 'relative', 1e-10 );
assertElementsAlmostEqual( quadriga_lib.calc_capacity( eye(2), [], [], [], 10 ), 2 * log2(6), 'relative', 1e-10 );
assertElementsAlmostEqual( quadriga_lib.calc_capacity( eye(2), [], 'normalize', [], 10 ), 2 * log2(11), 'relative', 1e-10 );
rate = quadriga_lib.calc_capacity( { single( hm{1} ) }, [], 'waterfill', [], -Inf );
assertEqual( rate, zeros(4, 2) );

%% DPC: two single-antenna users h1 = [1, a], h2 = [a, 1] at the SNR r; the first channel is encoded first
a = 0.7;
r = 10;
s = sqrt( r / rho(20, 9) );
hd = { complex( s * [1, a] ), complex( s * [a, 1] ) };
r1 = log2( 1 + r / 2 * (1 + a^2) );
C = log2( 1 + r / 2 * (1 + a)^2 ) + log2( 1 + r / 2 * (1 - a)^2 );
rate = quadriga_lib.calc_capacity( hd, B, 'dpc', [], [], 20 );
assertElementsAlmostEqual( rate(:), [r1; C - r1], 'relative', 1e-10 );
rate = quadriga_lib.calc_capacity( hd, B, {'dpc', 'blind'}, [], [], 20 );
assertElementsAlmostEqual( rate(:), [r1; C - r1], 'relative', 1e-10 );

% Rx node 1 (2 antennas, served by Tx node 1) receives Tx node 2, which serves Rx node 2 on its first antenna only and
% reaches Rx node 1 on its second antenna: "blind" lowers, "steered" removes the interference
H0 = 1e-6 * [1, 0.3j; 0.2, -0.8];
G = 1e-6 * [0, 1; 0, 0.6j];
h1 = complex( 1e-6 * [1, 0] );
i3 = [1, 2, 2; 1, 1, 2; 1, 1, 1; 1, 1, 1; 1, 1, 2];
aware = quadriga_lib.calc_capacity( {H0, G, h1}, B, 'dpc', i3, [], [30, 33] );
blind = quadriga_lib.calc_capacity( {H0, G, h1}, B, {'dpc', 'blind'}, i3, [], [30, 33] );
steered = quadriga_lib.calc_capacity( {H0, G, h1}, B, {'dpc', 'steered'}, i3, [], [30, 33] );
alone = quadriga_lib.calc_capacity( {H0}, B, 'dpc', [], [], 30 );
assertTrue( aware(1) > blind(1) + 1e-3 && aware(1) < alone - 1e-3 );
assertElementsAlmostEqual( steered(1), alone, 'relative', 1e-10 );

%% Linear precoders: a user with two antennas and one with one antenna on a scaled identity, rho / 3 per stream
a = 0.7e-6;
hl = { complex( a * [1, 0, 0; 0, 1, 0] ), complex( a * [0, 0, 1] ) };
c1 = log2( 1 + rho(30, 9) * a^2 / 3 );
rate = quadriga_lib.calc_capacity( hl, B, 'zf', [], [], 30 );
assertElementsAlmostEqual( rate(:), [2 * c1; c1], 'relative', 1e-10 );
rate = quadriga_lib.calc_capacity( hl, B, {'rzf', 'blind'}, [], [], 30 );
assertElementsAlmostEqual( rate(:), [2 * c1; c1], 'relative', 1e-10 );
ho = { complex( [1, 0.2j] ), complex( [0.3, 1] ), complex( [1, -1] ) };            % 3 streams at 2 Tx antennas
assertTrue( all( isnan( quadriga_lib.calc_capacity( ho, [], 'zf' ) ) ) );
assertTrue( all( isfinite( quadriga_lib.calc_capacity( ho, [], 'mrt' ) ) ) );

%% Uplink: two single-antenna UTs at one BS antenna with their own powers, BS noise figure 5 dB unless given
hu = { repmat( complex(h), [1, 1, 2] ), repmat( complex(g), [1, 1, 2] ) };
alone = log2( 1 + [ rho(20, 5) * abs(h)^2, rho(17, 5) * abs(g)^2 ] );
rate = quadriga_lib.calc_capacity( hu, B, 'uplink', [], [], [20, 17] );
assertEqual( size(rate), [2, 1, 2] );
assertElementsAlmostEqual( squeeze( rate(1, 1, :) ), alone(:), 'relative', 1e-12 );
sic = [ alone(1); log2( 1 + rho(20, 5) * abs(h)^2 + rho(17, 5) * abs(g)^2 ) - alone(1) ];      % Last UT decoded first
rate = quadriga_lib.calc_capacity( hu, B, {'uplink', 'mac'}, [], [], [20, 17] );
assertElementsAlmostEqual( squeeze( rate(1, 1, :) ), sic, 'relative', 1e-12 );
rate = quadriga_lib.calc_capacity( hu(1), B, 'uplink', [], [], 20, 7 );
assertElementsAlmostEqual( rate, log2( 1 + rho(20, 7) * abs(h)^2 ) * ones(2, 1), 'relative', 1e-12 );
assertEqual( quadriga_lib.calc_capacity( hu(1), B, 'uplink', [], [], 20, [] ), ...                   % NF [] = 5 dB
    quadriga_lib.calc_capacity( hu(1), B, 'uplink', [], [], 20, 5 ) );
gu = { complex( [1; 0.5j] ), complex( [0.3; 1] ) };                               % Uplink [n_bs, n_ut]
gd = { gu{1}.', gu{2}.' };
assertElementsAlmostEqual( quadriga_lib.calc_capacity( gd, [], {'uplink', 'reverse', 'mmse'} ), ...
    quadriga_lib.calc_capacity( gu, [], {'uplink', 'mmse'} ), 'relative', 1e-12 );

%% Outputs: none
quadriga_lib.calc_capacity( hm{1} / abs(h) );
assertElementsAlmostEqual( ans, log2(11) * ones(4, 2), 'relative', 1e-10 ); %#ok<NOANS>

%% Errors
assert_throws( @() quadriga_lib.calc_capacity(), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.calc_capacity( c, grid ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.calc_capacity( c, grid, B, [], [], [], [], 9, 1 ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.calc_capacity( hm, B, [], [], [], [], 9, 1 ), 'Wrong number of input arguments.' );
assert_throws( @() out3( hm ), 'Wrong number of output arguments.' );
assert_throws( @() quadriga_lib.calc_capacity( hm, B, [], ind - 1 ), 'cannot be 0 (1-based index)' );
ind2 = ind;
ind2(5, 2) = 2;                                                                % Another serving node in column 2
assert_throws( @() quadriga_lib.calc_capacity( hm, B, [], ind2 ), ...
    'Entry 2: The serving Tx node of the Rx node of this column differs' );                                  % C++
assert_throws( @() quadriga_lib.calc_capacity( c, 0, B, [], ind2 ), ...
    'Entry 2: The serving Tx node of the Rx node of this column differs' );                                  % C++
ind3 = ind;
ind3(2, 2) = 2;                                                                % Rx node 2 ...
ind3(5, 2) = 3;                                                                % ... served by "none" (n_tx + 1)
assert_throws( @() quadriga_lib.calc_capacity( c, 0, B, [], ind3 ), ...
    'Entry 2: The serving Tx node of the Rx node of this column is unknown' );                               % C++
ind4 = ind;
ind4(1, 2) = 3;                                                                % Interferer: Tx node 3
assert_throws( @() quadriga_lib.calc_capacity( c, 0, B, [], ind4, [], [20, 15] ), ...
    'Input ''tx_power_dBm'' must have one value or at least one per Tx node.' );                             % C++
assert_throws( @() quadriga_lib.calc_capacity( {c(1)}, 0, B ), 'Input ''chan'' must be a struct array, not a cell array.' );
assert_throws( @() quadriga_lib.calc_capacity( hm, B, 'dirty' ), 'unknown flag ''dirty''' );                 % C++
assert_throws( @() quadriga_lib.calc_capacity( hm, B, 'normalize', [], [], 20 ), ...
    'Flag ''normalize'' needs a fixed SNR; it cannot be used with ''tx_power_dBm''.' );                     % C++
assert_throws( @() quadriga_lib.calc_capacity( hm, B, [], [], 10, 20 ), ...
    'Inputs ''snr_dB'' and ''tx_power_dBm'' cannot be given together.' );                                    % C++
assert_throws( @() quadriga_lib.calc_capacity( hm, B, 'sic' ), 'Flag ''sic'' needs ''uplink''.' );          % C++
assert_throws( @() quadriga_lib.calc_capacity( hm, B, [], [], [], 20, [5, 7] ), ...
    'Input ''noise_figure_dB'' must have one value.' );                                                     % C++

%% Second output: the Tx power of each served UT; the shared uplink budget gives the DPC sum
G = { complex( [1; 0.2j] ), complex( [0.5j; 1] ) };                           % Uplink channels [n_bs, n_ut]
[ rate, power ] = quadriga_lib.calc_capacity( G, [], {'uplink', 'mac', 'sumpower'}, [], 10 );
assertEqual( size(power), size(rate) );
assertElementsAlmostEqual( sum( power(:) ), 20, 'relative', 1e-9 );          % Two UTs with rho = 10 each
dl = quadriga_lib.calc_capacity( G, [], {'dpc', 'reverse'}, [], 10 + 10 * log10(2) );
assertElementsAlmostEqual( sum( rate(:) ), sum( dl(:) ), 'relative', 2e-5 );
c2 = struct( 'coeff', { complex( [h, g] ), complex( [g, -h] ) }, 'delay', { 0, 0 } );     % Two UTs, two BS antennas
[ ~, power ] = quadriga_lib.calc_capacity( c2, 0, B, {'zf', 'waterfill'}, [], [], 30 );    % 30 dBm = 1 W
assertElementsAlmostEqual( sum( power(:) ), 1, 'relative', 1e-6 );
assert_throws( @() quadriga_lib.calc_capacity( G, [], {'uplink', 'sumpower'} ), ...
    'Flag ''sumpower'' needs ''uplink'' and ''mac''.' );                                                    % C++

end

% Request 3 outputs so that the output-count guard fires
function out3(varargin)
[~, ~, ~] = quadriga_lib.calc_capacity( varargin{:} ); %#ok<ASGLU>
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
