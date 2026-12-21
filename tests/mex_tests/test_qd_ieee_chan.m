% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_qd_ieee_chan
% MEX interface test for quadriga_lib.get_channels_ieee_indoor.
% Scope: argument and output handling, flags, 1-based indices, defaults, error paths.
% Physics validation lives in the Catch2 suite (test_qd_ieee_chan.cpp).

%% Setup
omni = quadriga_lib.generate_antenna( 'omni' );
xpol = quadriga_lib.generate_antenna( 'xpol' );
fn = @quadriga_lib.get_channels_ieee_indoor;

%% Basic call: model A, one STA at the TGn default position (AoD 45°, AoA 45°)
chan = fn( xpol, xpol, 'A' );
assertEqual( size(chan), [1, 1] );
assertEqual( fieldnames(chan)', { 'name', 'tx_pos', 'rx_pos', 'tx_orientation', 'rx_orientation', 'coeff', ...
    'delay', 'path_gain', 'center_freq' } );
assertEqual( chan.name, 'AP1_STA1' );
assertEqual( size(chan.coeff), [2, 2, 2] );                                     % LOS path and one tap, one snapshot
assertEqual( size(chan.delay), [2, 2, 2] );
assertEqual( size(chan.path_gain), [2, 1] );
assertEqual( chan.center_freq, 5.25e9 );
assertEqual( chan.tx_pos, [0; 0; 0] );
assertElementsAlmostEqual( chan.rx_pos, 4.99 * [cosd(45); sind(45); 0], 'absolute', 1e-12 );
assertElementsAlmostEqual( abs(chan.rx_orientation(3)), pi, 'absolute', 1e-12 );   % faces the AP

%% Optional inputs: omitted, [] and given defaults give the same channels
c0 = fn( omni, omni, 'B', [], [], 3 );
c1 = fn( omni, omni, 'B', [], [], 3, [], [], [], [], [], [], [], [], [], [], [] );
c2 = fn( omni, omni, 'B', 5.25e9, 1, 3, {}, 10e-9, 20, 0, 0, [], [], [], [0; 0], [], [] );
assertEqual( c1, c0 );
assertEqual( c2, c0 );
c3 = fn( omni, omni, 'B', [], [], 4 );                                          % seed
assertFalse( isequal( c3.coeff, c0.coeff ) );

%% Each input reaches C++, shown by its effect
c = fn( omni, omni, 'B', 2.4e9 );                                               % center_freq
assertEqual( c.center_freq, 2.4e9 );

c = fn( omni, omni, 'B', [], 3 );                                               % n_sta
assertEqual( { c.name }, { 'AP1_STA1', 'AP1_STA2', 'AP1_STA3' } );

c = fn( omni, omni, 'B', [], [], 3, [], 5e-9 );                                 % tap_spacing: interpolated taps
assertTrue( size(c.coeff, 3) > size(c0.coeff, 3) );

c = fn( omni, omni, 'B', [], [], 3, [], [], 1 );                                % n_subpath
assertEqual( size(c.coeff), size(c0.coeff) );
assertFalse( isequal( c.coeff, c0.coeff ) );

c = fn( omni, omni, 'B', [], 3, 3, [], [], [], [0, 1, 2] );                     % n_floors per STA: 3 m per floor
assertEqual( [ c(1).rx_pos(3), c(2).rx_pos(3), c(3).rx_pos(3) ], [0, 3, 6] );

[ ~, g0 ] = fn( omni, omni, 'B', [], 2, 3 );                                    % n_walls per STA, 5 dB each
[ ~, g1 ] = fn( omni, omni, 'B', [], 2, 3, [], [], [], [], [1; 2] );
assertElementsAlmostEqual( g1 - g0, [-5; -10], 'absolute', 1e-9 );

c = fn( omni, omni, 'B', [], [], 3, [], [], [], [], [], [0.01, 0.002] );        % time_grid
assertEqual( size(c.coeff, 4), 6 );
assertEqual( size(c.path_gain), [size(c.coeff, 3), 6] );
c = fn( omni, omni, 'B', [], [], 3, [], [], [], [], [], 0.01 );                 % default update interval: 1 ms
assertEqual( size(c.coeff, 4), 11 );

c = fn( omni, omni, 'B', [], [], 3, [], [], [], [], [], [0.01, 0.001], 2 );     % doppler: STA at 2 m/s
assertElementsAlmostEqual( norm( c.rx_pos(:, end) - c.rx_pos(:, 1) ), 0.02, 'absolute', 1e-12 );
h = c.rx_orientation(3);
assertElementsAlmostEqual( (c.rx_pos(1:2, end) - c.rx_pos(1:2, 1)) / 0.02, [cos(h); sin(h)], 'absolute', 1e-12 );

S = [ 1, -2; 2, 0; 1.5, NaN ];                                                  % sta_pos, NaN z
c = fn( omni, omni, 'B', [], 0, 3, [], [], [], [], [], [], [], S );
assertEqual( { c.name }, { 'AP1_STA1', 'AP1_STA2' } );
assertElementsAlmostEqual( [ c.rx_pos ], [ 1, -2; 2, 0; 1.5, 0 ], 'absolute', 0 );
c = fn( omni, omni, 'B', [], 0, 3, [], [], [], [], [], [], [], [3; 4] );       % two rows: z of the AP floor
assertEqual( c.rx_pos, [3; 4; 0] );

c = fn( omni, omni, 'B', [], 1, 3, [], [], [], [], [], [], [], [], [2; 1] );    % ap_pos, two rows: z = 0
assertEqual( c.tx_pos, [2; 1; 0] );

c = fn( omni, omni, 'B', [], 0, 3, [], [], [], [], [], [], [], S, [], [30, -60] );   % sta_angles_deg: heading
assertElementsAlmostEqual( [ c(1).rx_orientation(3), c(2).rx_orientation(3) ], [30, -60] * pi / 180, ...
    'absolute', 1e-12 );

[ ~, g2 ] = fn( omni, omni, 'B', [], 2, 3, [], [], [], [], [1; 2], [], [], [], [], [], ...
    [NaN, NaN, NaN, NaN, NaN, NaN, 7] );                                        % modelpar: wall_loss_dB
assertElementsAlmostEqual( g2 - g0, [-7; -14], 'absolute', 1e-9 );
c = fn( omni, omni, 'B', [], [], 3, 'los', [], [], [], [], [], [], [], [], [], 6 );   % modelpar: kf_dB
assertElementsAlmostEqual( c.path_gain(1) / c.path_gain(2), 10^0.6, 'relative', 1e-12 );

%% Flags
c = fn( omni, omni, 'B', [], [], 3, 'nlos' );                                   % one path less: no LOS path
assertEqual( size(c.coeff, 3), size(c0.coeff, 3) - 1 );
c = fn( omni, omni, 'B', [], 0, 3, 'los', [], [], [], [], [], [], [20; 0] );    % LOS at 20 m (beyond the breakpoint)
c1 = fn( omni, omni, 'B', [], 0, 3, [], [], [], [], [], [], [], [20; 0] );
assertEqual( size(c.coeff, 3), size(c1.coeff, 3) + 1 );

[ c, g ] = fn( omni, omni, 'B', [], [], 3, 'nolinkgain' );                      % the omni gain is 1
assertElementsAlmostEqual( c0.path_gain ./ c.path_gain, 10^(g / 10) * ones(size(c.path_gain)), 'relative', 1e-10 );

cd = fn( xpol, omni, 'F', [], 2, 3, [], [], [], [], [], [0.004, 0.002] );       % uplink: the transposed downlink
cu = fn( xpol, omni, 'F', [], 2, 3, 'uplink', [], [], [], [], [0.004, 0.002] );
assertEqual( { cu.name }, { 'STA1_AP1', 'STA2_AP1' } );
assertEqual( size(cd(2).coeff), [1, 2, size(cd(2).coeff, 3), 3] );
assertEqual( cu(2).coeff, permute( cd(2).coeff, [2, 1, 3, 4] ) );
assertEqual( cu(2).tx_pos, cd(2).rx_pos );

%% Outputs: two APs and two STAs at given positions, channels to all APs
A = [ -5, 5; 0, 0 ];
S = [ -4, 3; 1, 1 ];
[ c, g, ci ] = fn( omni, omni, 'B', [], 0, 3, { 'all', 'uplink' }, [], [], [], [], [], [], S, A );
assertEqual( size(c), [1, 4] );
assertEqual( { c.name }, { 'STA1_AP1', 'STA1_AP2', 'STA2_AP1', 'STA2_AP2' } );
assertEqual( size(g), [2, 2] );
assertTrue( isa(g, 'double') );
assertTrue( isa(ci, 'uint64') );
[ ~, srv ] = max( g, [], 2 );
assertEqual( srv, [1; 2] );
assertEqual( ci, uint64( [ 1, 2, 1, 2; 1, 1, 2, 2; 1, 1, 1, 1; 1, 2, 3, 4; 1, 1, 2, 2 ] ) );   % 1-based

[ c, g1, ci ] = fn( omni, omni, 'B', [], 0, 3, [], [], [], [], [], [], [], S, A );   % default: serving AP only
assertEqual( { c.name }, { 'AP1_STA1', 'AP2_STA2' } );
assertEqual( g1, g );
assertEqual( ci, uint64( [ 1, 2; 1, 2; 1, 1; 1, 4; 1, 2 ] ) );

fn( omni, omni, 'B', [], [], 3 );                                               % no output: ans
assertEqual( ans, c0 );
[ c, g ] = fn( omni, omni, 'B', [], [], 3 );                                    % fewer outputs, same values
assertEqual( c, c0 );
[ ~, ~, ci ] = fn( omni, omni, 'B', [], [], 3 );
assertEqual( ci, uint64( [1; 1; 1; 1; 1] ) );
assertEqual( size(g), [1, 1] );

%% Other classes: single, integer and transposed inputs
c = fn( omni, omni, 'B', single(5.25e9), int32(0), uint8(3), [], [], int16(20), [], [], ...
    single([0.002; 0.001]), single(0), single(S), single(A(:, 1)), single([10, 20]), single(NaN(7, 1)) );
assertEqual( size(c, 2), 2 );
assertEqual( size(c(1).coeff, 4), 3 );
assertElementsAlmostEqual( [ c(1).rx_orientation(3), c(2).rx_orientation(3) ], [10, 20] * pi / 180, ...
    'absolute', 1e-6 );

%% Errors
assert_throws( @() fn( omni, omni ), 'Wrong number of input arguments.' );
assert_throws( @() fn( omni, omni, 'B', [], [], [], [], [], [], [], [], [], [], [], [], [], [], [] ), ...
    'Wrong number of input arguments.' );
assert_throws( @() out4( omni, omni, 'B' ), 'Wrong number of output arguments.' );
assert_throws( @() fn( omni, omni, 'B', [], [], -2 ), 'Input ''seed'' must be -1 or a non-negative integer.' );
assert_throws( @() fn( omni, omni, 'B', [], [], [], { 'los', 'nlos' } ), ...
    'Input ''flags'' cannot have both ''los'' and ''nlos''.' );                                    % C++
assert_throws( @() fn( omni, omni, 'B', [], [], [], 'foo' ), 'foo' );                              % C++
assert_throws( @() fn( omni, omni, 'B', [], [], [], [], [], [], [], [], [], [1, 2, 3, 4, 5] ), ...
    'Input ''doppler'' must have at most 4 entries' );                                            % C++
assert_throws( @() fn( omni, omni, 'B', [], 0 ), 'Inputs ''n_sta'' and ''sta_pos'' give no STA.' );   % C++
assert_throws( @() fn( omni, omni, 'B', [], [], [], [], [], [], true ), ...
    'Input ''n_floors'' must hold numbers, not logical values.' );
assert_throws( @() fn( omni, omni, 'B', [], [], [], [], [], [], [], [], [], [], [1, 2; 0, 0], [], 0 ), ...
    'Input ''sta_angles_deg'' must have 1 to 3 rows' );                                           % C++

end

% Request 4 outputs so that the output-count guard fires
function out4(varargin)
[~, ~, ~, ~] = quadriga_lib.get_channels_ieee_indoor( varargin{:} ); %#ok<ASGLU>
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
